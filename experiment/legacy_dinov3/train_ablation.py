"""Run the official CAFuser trainer with DINOv3 ConvNeXt-Tiny."""

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import torch

# CAFuser also vendors OneFormer, which has a different train_net.py.
repo = Path.cwd()
sys.path.insert(0, str(repo))
import train_net
from detectron2.data import DatasetCatalog, MetadataCatalog
from detectron2.utils.events import EventStorage

import backbones  # Registers DINOv3 before Detectron2 builds the model.
from cafuser.data.datasets.register_muses_panoptic import load_muses_panoptic


CONFIG = "configs/muses/swin/cafuser_swin_tiny_bs8_180k_muses_clre.yaml"
DINO_BACKBONE = "build_cafuser_dinov3"

if Path(train_net.__file__).resolve() != repo / "train_net.py":
    raise ImportError(f"Expected the official CAFuser trainer in {repo}, got {train_net.__file__}")


def register_eval_split(split, manifest, expected_count):
    annotations = json.loads(manifest.read_text())
    image_ids = {item["id"] for item in annotations["images"]}
    mask_ids = {item["image_id"] for item in annotations["annotations"]}
    if not (
        len(annotations["images"]) == len(annotations["annotations"]) == expected_count
        and len(image_ids) == expected_count
        and image_ids == mask_ids
    ):
        raise ValueError(f"Invalid {split} manifest: {manifest}")
    metadata = MetadataCatalog.get("muses_panoptic_val").as_dict().copy()
    metadata.pop("name", None)
    metadata["panoptic_json"] = str(manifest)
    name = f"muses_panoptic_{split}"
    DatasetCatalog.register(
        name,
        lambda: load_muses_panoptic(
            metadata["image_root"], metadata["panoptic_root"], str(manifest), metadata
        ),
    )
    MetadataCatalog.get(name).set(**metadata)
    return name


def worker(options):
    os.environ["CAFUSER_BACKBONE_WEIGHTS"] = options.backbone_weights
    final_test = options.mode == "test"
    split, count = ("test150", 150) if final_test else ("dev100", 100)
    manifest = Path(options.splits) / f"{split}.json"
    eval_dataset = register_eval_split(split, manifest, count)
    train_count = len(DatasetCatalog.get("muses_panoptic_train"))
    if train_count != 1500:
        raise ValueError(f"Expected 1,500 official training scenes, found {train_count}")

    args = ["--num-gpus", str(options.num_gpus), "--config-file", CONFIG]
    if final_test:
        args.append("--eval-only")
    if options.resume:
        args.append("--resume")
    args.extend([
        "MODEL.BACKBONE.NAME", DINO_BACKBONE,
        "MODEL.WEIGHTS", options.model_weights if final_test else "",
        "DATASETS.TEST_PANOPTIC", f"('{eval_dataset}',)",
        "OUTPUT_DIR", options.output,
    ])
    if final_test:
        args.extend(["MODEL.IS_TRAIN", "False"])
    standard_args = train_net.default_argument_parser().parse_args(args)
    standard_args.inference_only = False
    if options.mode != "smoke":
        result = train_net.main(standard_args)
        if result is not None and train_net.comm.is_main_process():
            destination = Path(options.output) / f"{split}_results.json"
            destination.write_text(json.dumps(result, indent=2) + "\n")
        return

    cfg = train_net.setup(standard_args)
    trainer = train_net.Trainer(cfg)
    trainer.resume_or_load(resume=False)
    is_main = train_net.comm.is_main_process()
    started = time.monotonic()
    with EventStorage(0) as storage:
        trainer.run_step()
        if is_main:
            loss, _ = storage.latest()["total_loss"]
            if not math.isfinite(loss):
                raise RuntimeError(f"Nonfinite training loss: {loss}")
    torch.cuda.synchronize()
    if is_main:
        print(f"One official-sized training step passed in {time.monotonic() - started:.1f}s")
    trainer.model.eval()
    with torch.no_grad():
        batch = next(iter(trainer.build_test_loader(cfg, eval_dataset)))
        trainer.model(batch)
    torch.cuda.synchronize()
    train_net.comm.synchronize()
    if is_main:
        print("One full-resolution dev100 inference batch passed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backbone", required=True, choices=("dinov3",))
    parser.add_argument("--backbone-weights", required=True)
    parser.add_argument("--splits", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--mode", choices=("smoke", "train", "test"), required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--model-weights", default="")
    options = parser.parse_args()
    if not Path(options.backbone_weights).is_file():
        parser.error(f"Missing pretrained backbone weights: {options.backbone_weights}")
    if options.mode == "test" and not Path(options.model_weights).is_file():
        parser.error("Final testing requires a trained CAFuser checkpoint")
    if options.resume and options.mode != "train":
        parser.error("Resume applies to training")
    if options.mode == "train" and not options.resume:
        if (Path(options.output) / "last_checkpoint").exists():
            parser.error("An existing training run requires --resume or a fresh output directory")
    options.num_gpus = torch.cuda.device_count()
    if options.num_gpus < 1:
        parser.error("No GPUs are visible to the SCC job")
    train_net.launch(worker, options.num_gpus, dist_url="auto", args=(options,))
