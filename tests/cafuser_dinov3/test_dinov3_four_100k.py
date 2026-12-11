"""Check corrected CAFuser camera input and DINOv3 features on SCC."""

import argparse
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
import yaml
from PIL import Image
from safetensors import safe_open
from torch.nn import functional as F

from train_dinov3_four_100k import config_for_dinov3
from train_swin_four_100k import SwinTraining, verify_splits
from plateau_training import map_muses_record
from detectron2.data import DatasetCatalog, transforms as T
from detectron2.modeling import build_backbone


def check_camera(cfg, mapper_type, dataset, is_train):
    sample = DatasetCatalog.get(dataset)[0]
    rgb = np.asarray(Image.open(sample["file_name"]).convert("RGB"))
    assert np.any(rgb[..., 0] != rgb[..., 2])
    size = (128, 256)
    options = mapper_type.from_config(cfg, is_train=is_train)
    options["augmentations"] = [T.Resize(size, interp=Image.NEAREST)]
    mapper = mapper_type(**options)
    # Exercise the actual mapper without random sensor dropout.
    mapper.muses_loader.is_train = False
    transform = T.ResizeTransform(*rgb.shape[:2], *size, interp=Image.NEAREST)
    transformed = transform.apply_image(rgb.astype(np.float32))
    expected = torch.from_numpy(np.ascontiguousarray(transformed.transpose(2, 0, 1)))
    actual = map_muses_record(mapper, sample)
    assert torch.equal(actual["CAMERA"], expected), mapper_type.__name__
    assert set(actual["modalities"]) == {"CAMERA", "LIDAR", "RADAR", "EVENT_CAMERA"}
    projected = mapper.muses_loader.load_projected_modality("CAMERA", sample["file_name"])
    assert np.array_equal(projected, rgb)
    print(f"PASS {mapper_type.__name__} emits RGB with all four sensors", flush=True)
    return actual["CAMERA"]


def check_backbone(cfg, weights, camera):
    backbone = build_backbone(cfg).eval()
    assert backbone.res5_norm is not None
    mean = torch.tensor(cfg.MODEL.PIXEL_MEAN).view(1, -1, 1, 1)
    std = torch.tensor(cfg.MODEL.PIXEL_STD).view(1, -1, 1, 1)
    image = (camera[None] - mean) / std
    with safe_open(str(weights), framework="pt", device="cpu") as source:
        weight = source.get_tensor("head.norm.weight")
        bias = source.get_tensor("head.norm.bias")
    torch.testing.assert_close(backbone.res5_norm.weight, weight, atol=0, rtol=0)
    torch.testing.assert_close(backbone.res5_norm.bias, bias, atol=0, rtol=0)
    with torch.no_grad():
        raw = backbone.encoder(image)
        features = backbone(image)
        for level, value in zip(("res2", "res3", "res4"), raw[:3]):
            torch.testing.assert_close(features[level], value, atol=0, rtol=0)
        expected = F.layer_norm(raw[3].permute(0, 2, 3, 1), (768,), weight, bias, 1e-6)
        torch.testing.assert_close(features["res5"], expected.permute(0, 3, 1, 2))
        assert not torch.allclose(features["res5"], raw[3])
    backbone(image)["res5"].square().mean().backward()
    for parameter in (backbone.res5_norm.weight, next(backbone.encoder.parameters())):
        assert torch.isfinite(parameter.grad).all() and torch.count_nonzero(parameter.grad)
    print("PASS pretrained res5 normalization and gradients into the DINOv3 encoder", flush=True)


def check(options, output):
    torch.set_num_threads(2)
    cfg = config_for_dinov3(output, options.weights)
    compare = yaml.safe_load(cfg.dump())
    reference = yaml.safe_load(options.baseline_config.read_text())
    assert compare["MODEL"]["WEIGHTS"] == ""
    assert compare["MODEL"]["BACKBONE"]["NAME"] == "build_cafuser_dinov3_with_res5_norm"
    for model_config in (compare, reference):
        model_config.pop("OUTPUT_DIR")
        model_config["MODEL"].pop("WEIGHTS")
        model_config["MODEL"]["BACKBONE"].pop("NAME")
    assert compare == reference, "The effective training config differs from the Swin-T run"
    verify_splits(options.splits)
    print("PASS Swin-T configuration and 1,500 training / 250 evaluation scenes", flush=True)
    check_camera(cfg, SwinTraining.train_mapper, "muses_panoptic_train", True)
    camera = check_camera(cfg, SwinTraining.test_mapper, "muses_panoptic_val", False)
    check_backbone(cfg, options.weights, camera)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-config", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--splits", type=Path, required=True)
    options = parser.parse_args()
    os.environ.update(WANDB_MODE="disabled", WANDB_DISABLE_GIT="true",
                      WANDB_PROGRAM_RELPATH="train_dinov3_four_100k.py")
    with TemporaryDirectory(dir="/tmp") as directory:
        check(options, Path(directory))
