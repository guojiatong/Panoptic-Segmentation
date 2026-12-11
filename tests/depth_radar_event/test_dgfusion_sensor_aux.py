"""Check the sensor-head ablation on real MUSES records in the SCC environment."""

import argparse
import os
import random
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
import torch.distributed as dist
import yaml
from PIL import Image

os.environ.update(WANDB_MODE="disabled", WANDB_DISABLE_GIT="true", WANDB_PROGRAM_RELPATH="train_dgfusion_100k.py")

from train_dgfusion_100k import DGFusionTraining, config_for_run
from train_swin_four_100k import verify_splits
from plateau_training import map_muses_record, validation_loss_mode
from detectron2.checkpoint import DetectionCheckpointer
from detectron2.data import DatasetCatalog, transforms as T
from detectron2.modeling import build_model
from detectron2.utils.events import EventStorage
from dgfusion.modeling.sensor_activity import LOSS_NAMES, balanced_bce


def check(baseline_config, splits, scratch):
    baseline = yaml.safe_load(baseline_config.read_text())
    weights = Path(baseline["MODEL"]["WEIGHTS"])
    cfg = config_for_run(scratch, weights)
    actual = yaml.safe_load(cfg.dump())
    assert actual["MODEL"].pop("SENSOR_AUX") == {"ENABLED": True, "RADAR_WEIGHT": 1.0, "EVENT_WEIGHT": 1.0}
    for config in (actual, baseline):
        config.pop("OUTPUT_DIR")
    assert actual == baseline, "The effective config differs from the running DGFusion baseline"
    verify_splits(splits)
    print("PASS matched baseline config, initialization, and 1500/250 splits", flush=True)

    cfg = cfg.clone()
    cfg.defrost()
    cfg.MODEL.DEVICE = "cpu"
    cfg.INPUT.MIN_SIZE_TEST = 128
    cfg.INPUT.MAX_SIZE_TEST = 256
    cfg.freeze()
    torch.set_num_threads(2)
    options = DGFusionTraining.train_mapper.from_config(cfg)
    options.update(augmentations=[T.Resize((128, 256), interp=Image.NEAREST), T.HFlipTransform(256)],
                   semantic_prob=0.0, instance_prob=0.0)
    mapper = DGFusionTraining.train_mapper(**options)
    plain = DGFusionTraining.train_mapper(**dict(options, sensor_aux=False))
    train = DatasetCatalog.get(cfg.DATASETS.TRAIN[0])
    val = DatasetCatalog.get(cfg.DATASETS.TEST_PANOPTIC[0])

    def sample(using, record, dropped=()):
        using.muses_loader.should_drop_modality = lambda name: name in dropped
        random.seed(12)
        np.random.seed(12)
        torch.manual_seed(12)
        return map_muses_record(using, record)

    observed = sample(mapper, train[0])
    reference = sample(plain, train[0])
    assert observed["modalities"] == reference["modalities"]
    for name in reference["modalities"] + ["gt_depth", "sem_seg"]:
        assert torch.equal(observed[name], reference[name]), name
    hidden = sample(mapper, train[0], ("RADAR", "EVENT_CAMERA"))
    label = observed["gt_sensor_activity"]
    assert label.shape == (4, 16, 32) and label[3].all()
    assert (label[:3].flatten(1).sum(1) > 0).all(), "Expected radar and both polarities in the real sample"
    assert torch.equal(label, hidden["gt_sensor_activity"])
    assert not hidden["RADAR"].any() and not hidden["EVENT_CAMERA"].any()
    missing_rgb = sample(mapper, train[0], ("CAMERA",))["gt_sensor_activity"]
    assert not missing_rgb[3].any()
    x = torch.zeros(1, 1, 16, 32, requires_grad=True)
    empty = balanced_bce(x, label[None, :1], missing_rgb[None, 3:])
    assert empty.item() == 0 and not torch.autograd.grad(empty, x)[0].any()
    print("PASS input equality, aligned targets, simulated sensor dropout and empty supervision", flush=True)

    model = build_model(cfg)
    DetectionCheckpointer(model).load(str(weights))
    with EventStorage():
        model.train()
        losses = model([observed, hidden])
        assert "loss_depth" in losses and all(torch.isfinite(v).item() for v in losses.values()), losses.keys()
        for name, head in zip(LOSS_NAMES, (model.sensor_activity.radar, model.sensor_activity.event)):
            grads = torch.autograd.grad(losses[name], [head.local.weight, model.backbone.patch_embed.proj.weight], retain_graph=True)
            assert all(torch.isfinite(g).all() and g.abs().sum() > 0 for g in grads), name
            print(f"PASS {name}={losses[name].item():.6f} reaches its head and shared Swin-T", flush=True)
        sum(losses.values()).backward()
        assert all(p.grad is not None for p in model.parameters() if p.requires_grad)

        mapper.muses_loader.is_train = False
        with validation_loss_mode(model):
            validation = model([sample(mapper, val[0])])
        assert all(torch.isfinite(validation[name]) for name in LOSS_NAMES)

        def unexpected(*args):
            raise AssertionError("An auxiliary head ran during segmentation inference")

        model.eval()
        guard = model.sensor_activity.register_forward_pre_hook(unexpected)
        eval_sample = map_muses_record(DGFusionTraining.test_mapper(cfg, False), val[0])
        assert "gt_sensor_activity" not in eval_sample
        with torch.no_grad():
            outputs = model([eval_sample])[0]
        guard.remove()
        assert "panoptic_seg" in outputs and "sem_seg" in outputs
        print("PASS backward, validation losses, and segmentation inference with both heads bypassed", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-config", required=True, type=Path)
    parser.add_argument("--splits", required=True, type=Path)
    args = parser.parse_args()
    with TemporaryDirectory(dir="/tmp") as directory:
        scratch = Path(directory)
        dist.init_process_group("gloo", init_method=(scratch / "rendezvous").as_uri(), rank=0, world_size=1)
        try:
            check(args.baseline_config, args.splits, scratch)
        finally:
            dist.destroy_process_group()
