"""Epoch-based validation, learning rate, and checkpointing for the SCC replicas."""

import logging
import math
import weakref
from contextlib import contextmanager
from functools import partial
from pathlib import Path

import numpy as np
import torch
from torch.utils.data.distributed import DistributedSampler

from cafuser.data.dataset_mappers.muses_sdk.processing import utils as muses_projection
from cafuser.data.dataset_mappers.muses_test_dataset_mapper import MUSESTestDatasetMapper, build_augmentation
from cafuser.data.dataset_mappers.muses_unified_dataset_mapper import MUSESUnifiedDatasetMapper
from detectron2.checkpoint import DetectionCheckpointer
from detectron2.data import DatasetCatalog, build_detection_test_loader, build_detection_train_loader
from detectron2.engine import hooks
from detectron2.evaluation.evaluator import inference_context
from detectron2.evaluation.testing import flatten_results_dict
from detectron2.utils import comm
from detectron2.utils.events import EventStorage


TRAIN_SCENES = 1500
EVAL_EPOCHS = 10
LR_DIVISOR = 32
LOGGER = logging.getLogger("detectron2.trainer")


def filter_muses_points_by_distance(point_cloud, min_distance=1.0, max_distance=None):
    distances = np.sqrt(np.sum(point_cloud[:, :3] ** 2, axis=1))
    keep = distances >= min_distance
    if max_distance:
        keep &= distances <= max_distance
    return point_cloud[keep]


def map_muses_record(mapper, record):
    # Install the fix where the mapper runs, including in a spawned data worker.
    muses_projection.filter_points_by_distance = filter_muses_points_by_distance
    return mapper(record)


@contextmanager
def validation_loss_mode(model):
    with inference_context(model), torch.no_grad():
        # Open the two loss-path gates while leaving dropout and normalization in eval mode.
        model.training = True
        if model.condition_text_encoder_module is not None:
            model.condition_text_encoder_module.training = True
        yield


class ReplicaCheckpointer(DetectionCheckpointer):
    def save(self, name, **metadata):
        if not self.save_to_disk:
            return
        output = Path(self.save_dir)
        temporary = f".{name}.tmp"
        super().save(temporary, **metadata)
        (output / f"{temporary}.pth").replace(output / f"{name}.pth")
        if name == "model_last" and not self.has_checkpoint():
            marker = output / ".last_checkpoint.tmp"
            marker.write_text("model_last.pth\n")
            marker.replace(output / "last_checkpoint")

    def tag_last_checkpoint(self, last_filename_basename):
        # The parent saves a staged file. Publish the resume marker only after replacing it.
        return


class MusesTraining:
    train_mapper = MUSESUnifiedDatasetMapper
    test_mapper = MUSESTestDatasetMapper

    def __init__(self, cfg):
        super().__init__(cfg)
        model = getattr(self.model, "module", self.model)
        self.auxiliary_loss_names = tuple(
            name for head in ("sensor_activity", "boundary_supervision")
            for name in getattr(getattr(model, head, None), "loss_names", ())
        )
        self.checkpointer = ReplicaCheckpointer(
            self.model, self.cfg.OUTPUT_DIR,
            trainer=weakref.proxy(self), optimizer=self.optimizer,
            scheduler=self.scheduler, grad_scaler=self._trainer.grad_scaler,
        )

    @classmethod
    def build_train_loader(cls, cfg):
        mapper = partial(map_muses_record, cls.train_mapper(cfg, True))
        return build_detection_train_loader(cfg, mapper=mapper)

    @classmethod
    def build_test_loader(cls, cfg, dataset_name):
        mapper = partial(map_muses_record, cls.test_mapper(cfg, False))
        return build_detection_test_loader(cfg, dataset_name, mapper=mapper)

    def validation_loss(self, limit=None):
        cfg = self.cfg
        records = DatasetCatalog.get(cfg.DATASETS.TEST_PANOPTIC[0])[:limit]
        options = self.train_mapper.from_config(cfg, is_train=True)
        options.update(
            augmentations=build_augmentation(cfg, False), semantic_prob=0.0, instance_prob=0.0,
        )
        mapper = self.train_mapper(**options)
        mapper.muses_loader.is_train = False

        # Pad for the contrastive loss's collective, but report each scene once.
        sampler = DistributedSampler(records, shuffle=False)
        loader = build_detection_test_loader(
            records, mapper=partial(map_muses_record, mapper), sampler=sampler,
            num_workers=cfg.DATALOADER.NUM_WORKERS,
        )
        model = self.model.module
        device = torch.cuda.current_device()
        totals = torch.zeros(2 + len(self.auxiliary_loss_names), device=model.device, dtype=torch.float64)
        with validation_loss_mode(model), torch.random.fork_rng(devices=[device]):
            torch.random.default_generator.manual_seed(cfg.SEED)
            torch.cuda.manual_seed(cfg.SEED)
            for step, batch in enumerate(loader):
                losses = model(batch)
                if step * sampler.num_replicas + sampler.rank < len(records):
                    totals[0] += sum(losses.values())
                    totals[1] += len(batch)
                    for i, name in enumerate(self.auxiliary_loss_names, start=2):
                        totals[i] += losses[name]
        torch.distributed.all_reduce(totals)
        total, count, *auxiliary_sums = totals.tolist()
        if count != len(records) or not math.isfinite(total):
            raise RuntimeError(f"Invalid validation loss sum {total} across {count} of {len(records)} scenes")
        self.validation_auxiliary_losses = dict(zip(self.auxiliary_loss_names, (value / count for value in auxiliary_sums)))
        return total / count


class PlateauTraining(MusesTraining):
    def __init__(self, cfg):
        super().__init__(cfg)
        self.plateau_start_iter = 0

    def continue_from_checkpoint(self, path):
        checkpoint = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
        iteration = checkpoint["iteration"]
        if iteration != checkpoint["trainer"]["iteration"] or not 0 <= iteration < self.max_iter - 1:
            raise ValueError(f"Invalid continuation iteration {iteration} in {path}")
        self.model.module.load_state_dict(checkpoint["model"])
        self.start_iter = self.plateau_start_iter = iteration + 1
        LOGGER.info("Loaded CAFuser weights from %s after %d completed iterations", path, self.start_iter)

    def state_dict(self):
        state = super().state_dict()
        state["plateau_start_iter"] = self.plateau_start_iter
        return state

    def load_state_dict(self, state):
        super().load_state_dict(state)
        self.plateau_start_iter = state.get("plateau_start_iter", 0)

    @classmethod
    def build_lr_scheduler(cls, cfg, optimizer):
        return torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="max", factor=0.5, patience=0, threshold=0.0,
            min_lr=[group["lr"] / LR_DIVISOR for group in optimizer.param_groups],
            eps=0.0,
        )

    def build_hooks(self):
        result = [hooks.IterationTimer()]
        if comm.is_main_process():
            result.append(hooks.PeriodicWriter(self.build_writers(), period=20))
        return result

    def finish_epoch(self, epoch):
        improved = False
        metadata = {"epoch": epoch}
        main = comm.is_main_process()
        self.storage.put_scalar("epoch", epoch, smoothing_hint=False)
        if epoch % EVAL_EPOCHS == 0:
            results = self.test(self.cfg, self.model.module)
            loss = self.validation_loss()
            pq = comm.all_gather(results["panoptic_seg"]["PQ"] if main else None)[0]
            if not math.isfinite(pq):
                raise RuntimeError(f"Invalid dev100 PQ: {pq}")
            improved = pq > self.scheduler.best
            self.scheduler.step(pq)
            metadata.update(dev100_pq=pq, validation_total_loss=loss)
            learning_rate = max(group["lr"] for group in self.optimizer.param_groups)
            self.storage.put_scalar("lr", learning_rate, smoothing_hint=False)
            if main:
                for name, value in flatten_results_dict(results).items():
                    self.storage.put_scalar(name, value, smoothing_hint=False)
                self.storage.put_scalar("validation_total_loss", loss, smoothing_hint=False)
                LOGGER.info("Epoch %d dev100 PQ %.4f loss %.6f LR %.8g", epoch, pq, loss, learning_rate)
        if main:
            if improved:
                self.checkpointer.save("model_best", **metadata)
            self.checkpointer.save("model_last", **metadata)

    def train(self):
        if self.start_iter >= self.max_iter or self.at_lr_floor():
            LOGGER.info("The resumed run already reached its stop condition")
            return
        batch_size = self.cfg.SOLVER.IMS_PER_BATCH
        LOGGER.info(
            "Starting at iteration %d with global batch %d. Evaluating dev100 every %d epochs.",
            self.start_iter, batch_size, EVAL_EPOCHS,
        )
        self.iter = self.start_iter
        with EventStorage(self.start_iter) as self.storage:
            try:
                self.before_train()
                for self.iter in range(self.start_iter, self.max_iter):
                    self.before_step()
                    self.run_step()
                    lr = max(group["lr"] for group in self.optimizer.param_groups)
                    self.storage.put_scalar("lr", lr, smoothing_hint=False)
                    stage_step = self.iter - self.plateau_start_iter
                    epoch = (stage_step + 1) * batch_size // TRAIN_SCENES
                    epoch_finished = epoch != stage_step * batch_size // TRAIN_SCENES
                    if epoch_finished:
                        self.finish_epoch(epoch)
                    self.after_step()
                    if epoch_finished and self.at_lr_floor():
                        LOGGER.info("Stopping at 1/%d of the initial learning rate", LR_DIVISOR)
                        break
                self.iter += 1
            finally:
                self.after_train()

    def at_lr_floor(self):
        return all(
            group["lr"] <= floor
            for group, floor in zip(self.optimizer.param_groups, self.scheduler.min_lrs)
        )
