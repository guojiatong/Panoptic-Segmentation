"""Cache soft panoptic targets from the frozen 60k DGFusion SAM 3 teacher."""

import argparse
import json
import os
from pathlib import Path
import sys

import numpy as np


ROOT = Path(__file__).resolve().parent
TEACHER = ROOT / "teacher"
TEACHER_ITERATION = 60_000
NUM_SCENES = 1_500


def training_ids():
    manifest = Path(os.environ["DETECTRON2_DATASETS"]) / "muses/gt_panoptic/train.json"
    images = json.loads(manifest.read_text())["images"]
    ids = sorted({image["id"] for image in images})
    if len(ids) != NUM_SCENES or len(images) != NUM_SCENES:
        raise ValueError(f"Expected {NUM_SCENES} unique scenes in {manifest}")
    return ids


def verify_cache(cache, ids):
    expected = {f"{scene}.npz" for scene in ids}
    actual = {path.name for path in cache.glob("*.npz")}
    if actual != expected:
        raise ValueError(f"Teacher cache has {len(expected - actual)} missing and {len(actual - expected)} unexpected scenes")
    matches = 0
    for filename in sorted(expected):
        with np.load(cache / filename, allow_pickle=False) as data:
            matches += len(data["segment_ids"])
    if matches == 0:
        raise ValueError("The teacher cache contains no matched queries")
    print(f"Verified 60k teacher targets for all {len(ids):,} training scenes ({matches:,} accepted queries)", flush=True)


def generate_cache(cache, ids, shard):
    import torch
    from PIL import Image
    from panopticapi.utils import rgb2id

    from panoptic_distillation import PANOPTIC_TASK, select_teacher_targets

    sys.path[:0] = [str(TEACHER / "DGFusion"), str(TEACHER)]
    from dgfusion import MUSESTestDatasetMapper
    from detectron2.data import DatasetCatalog
    from detectron2.modeling import build_model
    import sam3_backbone  # Registers the teacher's original adapter.
    import test_net
    from plateau_training import map_muses_record

    torch.cuda.set_device(shard)
    args = test_net.default_argument_parser().parse_args([
        "--config-file", str(TEACHER / "run/config.yaml"), "--eval-only", "--num-gpus", "1",
        "OUTPUT_DIR", str(TEACHER / f"cache-log-{shard}"), "MODEL.WEIGHTS", "",
        "MODEL.DEVICE", f"cuda:{shard}",
    ])
    args.inference_only = False
    cfg = test_net.setup(args)
    model = build_model(cfg)
    state = torch.load(TEACHER / "model_60k.pth", map_location="cpu", mmap=True, weights_only=True)
    if state["iteration"] != TEACHER_ITERATION:
        raise ValueError(f"Expected the {TEACHER_ITERATION}-iteration teacher")
    model.load_state_dict(state["model"], strict=True)
    del state
    model.eval().requires_grad_(False)
    mapper = MUSESTestDatasetMapper(cfg, False)
    records = {item["image_id"]: item for item in DatasetCatalog.get("muses_panoptic_train")}
    if set(records) != set(ids):
        raise ValueError("The teacher mapper and official training manifest have different scene IDs")

    print(f"Shard {shard} loaded frozen teacher weights at {TEACHER_ITERATION:,}", flush=True)
    with torch.inference_mode():
        for position, index in enumerate(range(shard, len(ids), 2), 1):
            scene = ids[index]
            destination = cache / f"{scene}.npz"
            if not destination.is_file():
                record = records[scene].copy()
                with Image.open(record.pop("pan_seg_file_name")) as label:
                    panoptic = torch.from_numpy(rgb2id(np.asarray(label.convert("RGB"))))
                segments = record.pop("segments_info")
                record.pop("sem_seg_file_name", None)
                sample = map_muses_record(mapper, record)
                if sample["task"] != PANOPTIC_TASK or set(sample["modalities"]) != {
                    "CAMERA", "LIDAR", "RADAR", "EVENT_CAMERA",
                }:
                    raise ValueError(f"Unexpected teacher inputs for {scene}")
                outputs, resized, padded = model([sample], raw_panoptic=True)
                torch.cuda.manual_seed(cfg.SEED + index)
                targets = select_teacher_targets(outputs, panoptic, segments, resized, padded, model.criterion.matcher)
                if not all(np.isfinite(targets[name]).all() for name in ("class_logits", "mask_logits")):
                    raise FloatingPointError(f"Nonfinite teacher logits for {scene}")
                stage = destination.with_suffix(".npz.tmp")
                with stage.open("wb") as stream:
                    np.savez_compressed(stream, **targets)
                stage.replace(destination)
            if position == 1 or position % 50 == 0:
                print(f"Shard {shard} cached {position}/{len(ids[shard::2])} scenes", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--shard", type=int, choices=(0, 1))
    mode.add_argument("--verify", action="store_true")
    options = parser.parse_args()
    cache = Path(os.environ["DGFUSION_DISTILL_CACHE"])
    ids = training_ids()
    if options.verify:
        verify_cache(cache, ids)
    else:
        generate_cache(cache, ids, options.shard)
