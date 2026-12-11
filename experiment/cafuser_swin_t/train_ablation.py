"""Run the official CAFuser trainer for the project ablations."""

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

from cafuser.data.datasets.register_muses_panoptic import load_muses_panoptic


CONFIG = "configs/muses/swin/cafuser_swin_tiny_bs8_180k_muses_clre.yaml"
DINO_BACKBONE = "build_cafuser_dinov3"
SENSORS = ("CAMERA", "LIDAR", "EVENT_CAMERA", "RADAR")
DISABLED_SENSORS = {
    "four": (),
    "rgb": ("LIDAR", "EVENT_CAMERA", "RADAR"),
    "rgb_lidar": ("EVENT_CAMERA", "RADAR"),
}

if Path(train_net.__file__).resolve() != repo / "train_net.py":
    raise ImportError(f"Expected the official CAFuser trainer in {repo}, got {train_net.__file__}")


class RGBOnlyTrainer(train_net.Trainer):
    @classmethod
    def build_model(cls, cfg):
        model = super().build_model(cfg)
        # The official RGB-only forward bypasses fusion. Keep its unused
        # parameters out of the optimizer, which expects every gradient.
        model.fusion_module.requires_grad_(False)
        return model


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
    use_dinov3 = options.backbone == "dinov3"
    if use_dinov3:
        import backbones  # Registers DINOv3 before Detectron2 builds the model.

        os.environ["CAFUSER_BACKBONE_WEIGHTS"] = options.backbone_weights
    base_trainer = RGBOnlyTrainer if options.sensors == "rgb" else train_net.Trainer
    if options.plateau_replica:
        from plateau_training import PlateauTraining

        class ReplicaTrainer(PlateauTraining, base_trainer):
            def resume_or_load(self, resume=True):
                if options.continue_from:
                    self.continue_from_checkpoint(options.continue_from)
                else:
                    super().resume_or_load(resume=resume)

        train_net.Trainer = ReplicaTrainer
    else:
        train_net.Trainer = base_trainer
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
    weights = "" if use_dinov3 else options.backbone_weights
    args.extend([
        "MODEL.WEIGHTS", options.model_weights if final_test else weights,
        "DATASETS.TEST_PANOPTIC", f"('{eval_dataset}',)",
        "OUTPUT_DIR", options.output,
    ])
    if use_dinov3:
        args.extend(["MODEL.BACKBONE.NAME", DINO_BACKBONE])
    if options.plateau_replica:
        args.extend([
            "SOLVER.IMS_PER_BATCH", "9",
            "SOLVER.LR_SCHEDULER_NAME", "ReduceLROnPlateau",
            "SOLVER.CHECKPOINT_PERIOD", "0",
            "TEST.EVAL_PERIOD", "0",
        ])
    disabled_sensors = DISABLED_SENSORS[options.sensors]
    for sensor in disabled_sensors:
        args.extend([f"DATASETS.MODALITIES.{sensor}.LOAD", "False"])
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
    model = getattr(trainer.model, "module", trainer.model)
    expected_sensors = set(SENSORS).difference(disabled_sensors)
    if set(model.modalities) != expected_sensors:
        raise RuntimeError(f"Expected sensors {sorted(expected_sensors)}, got {model.modalities}")
    if is_main:
        print(f"CAFuser inputs: {', '.join(model.modalities)}")
    started = time.monotonic()
    # Mixed precision can skip initial updates while it lowers the loss scale.
    with EventStorage(trainer.start_iter) as storage:
        for iteration in range(trainer.start_iter, trainer.start_iter + 12):
            trainer.iter = iteration
            trainer.run_step()
            if is_main:
                loss, _ = storage.latest()["total_loss"]
                if not math.isfinite(loss):
                    raise RuntimeError(f"Nonfinite training loss: {loss}")
            storage.step()
    if not trainer.optimizer.state:
        raise RuntimeError("No optimizer update completed during preflight")
    torch.cuda.synchronize()
    if is_main:
        print(f"12 full batches and optimizer updates verified in {time.monotonic() - started:.1f}s")
    trainer.model.eval()
    with torch.no_grad():
        batch = next(iter(trainer.build_test_loader(cfg, eval_dataset)))
        trainer.model(batch)
    torch.cuda.synchronize()
    train_net.comm.synchronize()
    if is_main:
        print("One full-resolution dev100 inference batch passed")
    if options.plateau_replica:
        loss = trainer.validation_loss(limit=4)
        if is_main:
            print(f"Three-GPU dev100 loss preflight passed: {loss:.6f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backbone", required=True, choices=("dinov3", "swin_t"))
    parser.add_argument("--backbone-weights", required=True)
    parser.add_argument("--sensors", choices=DISABLED_SENSORS, default="four")
    parser.add_argument("--splits", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--mode", choices=("smoke", "train", "test"), required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--continue-from", help="Use the weights and iteration of an earlier ablation")
    parser.add_argument("--plateau-replica", action="store_true")
    parser.add_argument("--model-weights", default="")
    options = parser.parse_args()
    if not Path(options.backbone_weights).is_file():
        parser.error(f"Missing pretrained backbone weights: {options.backbone_weights}")
    if options.mode == "test" and not Path(options.model_weights).is_file():
        parser.error("Final testing requires a trained CAFuser checkpoint")
    if options.resume and options.mode != "train":
        parser.error("Resume applies to training")
    if options.continue_from:
        if not options.plateau_replica or options.resume or options.mode == "test":
            parser.error("Continuation requires a new plateau replica training or smoke directory")
        if not Path(options.continue_from).is_file():
            parser.error(f"Missing continuation checkpoint: {options.continue_from}")
    if options.mode == "train" and not options.resume:
        if (Path(options.output) / "last_checkpoint").exists():
            parser.error("An existing training run requires --resume or a fresh output directory")
    options.num_gpus = torch.cuda.device_count()
    if options.plateau_replica and (options.mode == "test" or options.num_gpus != 3):
        parser.error("Plateau replica training and smoke tests require exactly three GPUs")
    if options.num_gpus < 1:
        parser.error("No GPUs are visible to the SCC job")
    train_net.launch(worker, options.num_gpus, dist_url="auto", args=(options,))
