"""Continue fine-tuned CAFuser SAM 3 with two four-scene groups on one GPU."""

import math
import time
from functools import partial
from itertools import islice

import torch
from torch.utils.checkpoint import checkpoint

from detectron2.data import DatasetCatalog, build_detection_test_loader
from plateau_training import build_augmentation, map_muses_record, validation_loss_mode
from train_sam3_four_100k import config_for_sam3
from train_swin_four_100k import GLOBAL_BATCH, SwinTraining, main, run_training


GROUPS = 2
CONTRASTIVE_OUTPUTS = {
    "contrastive": ("contrastive_logits", "texts"),
    "condition": ("condition_contrastive_logits", "condition_texts"),
}


def group_forward(model, batch, mask_count, average_mask_count):
    criterion = model.criterion
    features = {}
    configured_losses = criterion.losses
    contrastive_keys = [
        key for name in configured_losses for key in CONTRASTIVE_OUTPUTS.get(name, ())
    ]

    def capture_features(_, args):
        features.update({key: args[0][key] for key in contrastive_keys})

    handle = criterion.register_forward_pre_hook(capture_features)
    criterion.losses = [name for name in configured_losses if name not in CONTRASTIVE_OUTPUTS]
    try:
        losses = model(batch)
    finally:
        criterion.losses = configured_losses
        handle.remove()

    # The two-GPU criterion divides each rank's mask sums by the mean target count.
    scale = max(1, mask_count) / average_mask_count
    for name in losses:
        if name.startswith(("loss_mask", "loss_dice")):
            losses[name] = losses[name] * scale
    return losses, features


def grouped_losses(model, batches, *, recompute=False):
    counts = [sum(len(scene["instances"]) for scene in batch) for batch in batches]
    average_mask_count = max(1, sum(counts) / len(batches))
    forward = partial(checkpoint, group_forward, use_reentrant=False) if recompute else group_forward
    groups = [
        forward(model, batch, count, average_mask_count) for batch, count in zip(batches, counts)
    ]
    losses = {
        name: sum(values[name] for values, _ in groups) / len(groups)
        for name in groups[0][0]
    }
    features = {
        name: torch.cat([values[name] for _, values in groups], dim=0)
        for name in groups[0][1]
    }
    criterion = model.criterion
    for name in criterion.losses:
        if name in CONTRASTIVE_OUTPUTS:
            values = criterion.get_loss(name, features, None, None, average_mask_count)
            losses.update({key: value * criterion.weight_dict[key] for key, value in values.items()})
    return losses


class SingleGPUTraining(SwinTraining):
    @classmethod
    def build_train_loader(cls, cfg):
        cfg = cfg.clone()
        cfg.defrost()
        cfg.SOLVER.IMS_PER_BATCH = GLOBAL_BATCH // GROUPS
        cfg.freeze()
        return super().build_train_loader(cfg)

    def run_step(self):
        amp = self._trainer
        amp.iter = self.iter
        start = time.perf_counter()
        batches = [next(amp._data_loader_iter) for _ in range(GROUPS)]
        data_time = time.perf_counter() - start
        amp.optimizer.zero_grad()
        with torch.cuda.amp.autocast():
            losses = grouped_losses(self.model, batches, recompute=True)
        amp.grad_scaler.scale(sum(losses.values())).backward()
        amp._write_metrics(losses, data_time)
        amp.grad_scaler.step(amp.optimizer)
        amp.grad_scaler.update()

    def validation_loss(self, limit=None):
        cfg = self.cfg
        records = DatasetCatalog.get(cfg.DATASETS.TEST_PANOPTIC[0])[:limit]
        options = self.train_mapper.from_config(cfg, is_train=True)
        options.update(augmentations=build_augmentation(cfg, False), semantic_prob=0.0, instance_prob=0.0)
        mapper = self.train_mapper(**options)
        mapper.muses_loader.is_train = False
        loader = build_detection_test_loader(
            records, mapper=partial(map_muses_record, mapper), num_workers=cfg.DATALOADER.NUM_WORKERS,
        )
        model = self.model
        total = torch.zeros((), device=model.device, dtype=torch.float64)
        count = 0
        with validation_loss_mode(model), torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            torch.random.default_generator.manual_seed(cfg.SEED)
            torch.cuda.manual_seed(cfg.SEED)
            batches = iter(loader)
            while pair := list(islice(batches, GROUPS)):
                total += sum(grouped_losses(model, pair).values()) * len(pair)
                count += len(pair)
        value = total.item()
        if count != len(records) or not count or not math.isfinite(value):
            raise RuntimeError(f"Invalid validation loss sum {value} across {count} scenes")
        return value / count


def worker(options):
    if not (options.resume or options.preflight):
        raise ValueError("This entry point requires --resume or --preflight")
    cfg = config_for_sam3(options.output, options.weights)
    run_training(options, cfg, SingleGPUTraining, "CAFuser SAM 3 (one GPU)")


if __name__ == "__main__":
    main(worker, 1, __doc__)
