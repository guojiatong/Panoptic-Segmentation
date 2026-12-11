"""Resume CAFuser SAM 3 on three GPUs with the original eight-scene objective."""

from contextlib import contextmanager
from functools import partial
from itertools import islice
import math

import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint, set_checkpoint_early_stop
from torch.utils.data import SequentialSampler

from detectron2.data import DatasetCatalog, build_detection_test_loader, build_detection_train_loader
from detectron2.data.samplers import TrainingSampler
from detectron2.utils import comm
from oneformer.modeling.criterion import dist_collect
from plateau_training import build_augmentation, map_muses_record, validation_loss_mode
from train_sam3_four_100k import config_for_sam3
from train_sam3_single_l40s import group_forward, grouped_losses
from train_swin_four_100k import GLOBAL_BATCH, SwinTraining, main, run_training


RANK_EDGES = (0, 3, 6, GLOBAL_BATCH)
GPU_COUNT = len(RANK_EDGES) - 1
SCC_GROUP_SIZE = GLOBAL_BATCH // 2


class UnevenTrainingSampler(TrainingSampler):
    def __iter__(self):
        start, stop = RANK_EDGES[self._rank : self._rank + 2]
        indices = self._infinite_indices()
        while True:
            yield from list(islice(indices, GLOBAL_BATCH))[start:stop]


@contextmanager
def local_losses(criterion):
    previous = getattr(criterion, "local_losses", False)
    criterion.local_losses = True
    try:
        yield
    finally:
        criterion.local_losses = previous


def forward_scene(model, scene, mask_count, mask_normalizer, _rng_device):
    with local_losses(model.criterion):
        return group_forward(model, [scene], mask_count, mask_normalizer)


def collect_features(local):
    sizes = [stop - start for start, stop in zip(RANK_EDGES, RANK_EDGES[1:])]
    max_size = max(sizes)
    padded = F.pad(local, (0, 0, 0, max_size - len(local))).contiguous()
    gathered = dist_collect(padded).split(max_size)
    return torch.cat([features[:size] for features, size in zip(gathered, sizes)])


def contrastive_loss(criterion, features, rank_start, image_key, text_key, logit_scale):
    image = criterion.normalize_features(features[image_key].float())
    text = criterion.normalize_features(features[text_key])
    labels = torch.arange(len(image), device=image.device, dtype=torch.long) + rank_start
    logits_image = image @ collect_features(text).t()
    logits_text = text @ collect_features(image).t()
    return criterion.compute_loss(logits_image, logits_text, labels, logit_scale)


def training_losses(model, scenes, queries):
    rank = comm.get_rank()
    start, stop = RANK_EDGES[rank : rank + 2]
    if len(scenes) != stop - start:
        raise ValueError(f"Rank {rank} expected {stop-start} scenes, got {len(scenes)}")
    criterion = model.criterion
    masks = [len(scene["instances"]) for scene in scenes]
    partitions = [(start + i) // SCC_GROUP_SIZE for i in range(len(scenes))]
    eos = criterion.eos_coef
    label_weights = [queries * eos + min(n, queries) * (1.0 - eos) for n in masks]
    totals = torch.zeros(3, device=model.device, dtype=torch.float64)
    totals[0] = sum(masks)
    for partition, weight in zip(partitions, label_weights):
        totals[partition + 1] += weight
    torch.distributed.all_reduce(totals)
    mask_total, *group_weights = totals.tolist()

    # Preserve the two logical SCC classification groups and the global mask denominator.
    mask_normalizer = max(2, mask_total) / GPU_COUNT
    losses, feature_batches = {}, []
    # The scripted mask losses cannot propagate checkpoint's early-stop signal.
    with set_checkpoint_early_stop(False):
        for scene, count, partition, weight in zip(scenes, masks, partitions, label_weights):
            # Pass a CUDA buffer so recomputation replays CUDA RNG for CPU-loaded scenes.
            values, features = checkpoint(
                forward_scene, model, scene, count, mask_normalizer, model.pixel_mean, use_reentrant=False,
            )
            feature_batches.append(features)
            label_scale = GPU_COUNT * weight / (2 * group_weights[partition])
            for name, value in values.items():
                if name.startswith("loss_ce"):
                    value = value * label_scale
                elif not name.startswith(("loss_mask", "loss_dice")):
                    raise ValueError(f"Unexpected per-scene loss: {name}")
                losses[name] = losses.get(name, 0) + value

    features = {key: torch.cat([batch[key] for batch in feature_batches]) for key in feature_batches[0]}
    contrastive_scale = GPU_COUNT * len(scenes) / GLOBAL_BATCH
    for name, image_key, text_key, scale in (
        ("loss_contrastive", "contrastive_logits", "texts", criterion.contrast_logit_scale),
        ("loss_condition", "condition_contrastive_logits", "condition_texts", criterion.condition_logit_scale),
    ):
        loss = contrastive_loss(criterion, features, start, image_key, text_key, scale)
        losses[name] = contrastive_scale * criterion.weight_dict[name] * loss
    return losses


class ThreeGPUTraining(SwinTraining):
    @classmethod
    def build_model(cls, cfg):
        model = super().build_model(cfg)
        original_forward = model.forward
        queries = cfg.MODEL.ONE_FORMER.NUM_OBJECT_QUERIES

        def forward(scenes):
            if model.training and len(scenes) > 1:
                return training_losses(model, scenes, queries)
            return original_forward(scenes)

        model.forward = forward
        return model

    @classmethod
    def build_train_loader(cls, cfg):
        records = DatasetCatalog.get(cfg.DATASETS.TRAIN[0])
        sampler = UnevenTrainingSampler(len(records))
        rank = comm.get_rank()
        local_batch = RANK_EDGES[rank + 1] - RANK_EDGES[rank]
        loader_cfg = cfg.clone()
        loader_cfg.defrost()
        loader_cfg.SOLVER.IMS_PER_BATCH = local_batch * GPU_COUNT
        loader_cfg.freeze()
        mapper = partial(map_muses_record, cls.train_mapper(cfg, True))
        return build_detection_train_loader(loader_cfg, mapper=mapper, sampler=sampler)

    def validation_loss(self, limit=None):
        cfg = self.cfg
        records = DatasetCatalog.get(cfg.DATASETS.TEST_PANOPTIC[0])[:limit]
        pairs = [records[i : i + 2] for i in range(0, len(records), 2)]
        paired_records = [scene for pair in pairs[comm.get_rank() :: GPU_COUNT] for scene in pair]
        model = self.model.module
        totals = torch.zeros(2, device=model.device, dtype=torch.float64)
        if paired_records:
            options = self.train_mapper.from_config(cfg, is_train=True)
            options.update(augmentations=build_augmentation(cfg, False), semantic_prob=0.0, instance_prob=0.0)
            mapper = self.train_mapper(**options)
            mapper.muses_loader.is_train = False
            loader = build_detection_test_loader(
                paired_records, mapper=partial(map_muses_record, mapper),
                sampler=SequentialSampler(paired_records), num_workers=cfg.DATALOADER.NUM_WORKERS,
            )
            device = torch.cuda.current_device()
            with validation_loss_mode(model), local_losses(model.criterion), torch.random.fork_rng(devices=[device]):
                torch.random.default_generator.manual_seed(cfg.SEED)
                torch.cuda.manual_seed(cfg.SEED)
                batches = iter(loader)
                while pair := list(islice(batches, 2)):
                    totals[0] += sum(grouped_losses(model, pair).values()) * len(pair)
                    totals[1] += len(pair)
        torch.distributed.all_reduce(totals)
        total, count = totals.tolist()
        if count != len(records) or not count or not math.isfinite(total):
            raise RuntimeError(f"Invalid validation loss sum {total} across {count} scenes")
        return total / count


def worker(options):
    cfg = config_for_sam3(options.output, options.weights)
    run_training(options, cfg, ThreeGPUTraining, "CAFuser SAM 3 (three GPUs)", prior_best_host="scc1.bu.edu")


if __name__ == "__main__":
    main(worker, GPU_COUNT, __doc__)
