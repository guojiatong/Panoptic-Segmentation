"""Check the SAM 3 feature adapter and CAFuser training configuration on CPU."""

import argparse
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
import yaml
from torch import nn

from backbones import CHANNELS, LEVELS, STRIDES
from sam3_backbone import SAM3Backbone, VISION_PREFIX, load_vision_weights
from train_sam3_four_100k import config_for_sam3
from train_swin_four_100k import verify_splits
from sam3.model.vitdet import ViT
from sam3.model_builder import _create_vit_neck


def check_backbone(scratch):
    # Exercise Meta's actual trunk and neck at a smaller width and depth.
    def build_small():
        return SAM3Backbone(_create_vit_neck(nn.Identity(), ViT(
            img_size=112, pretrain_img_size=56, patch_size=14, embed_dim=32,
            depth=2, num_heads=4, mlp_ratio=2, use_rope=True, use_interp_rope=True,
            window_size=4, global_att_blocks=(1,), rel_pos_blocks=(),
            retain_cls_token=False, ln_pre=True, bias_patch_embed=False,
        )))

    source = build_small()
    state = source.vision.state_dict()
    checkpoint = scratch / "vision_fixture.pt"
    torch.save({"model": {VISION_PREFIX + key: value for key, value in state.items()}}, checkpoint)
    model = build_small()
    load_vision_weights(model.vision, checkpoint)
    for key, value in model.vision.state_dict().items():
        torch.testing.assert_close(value, state[key], atol=0, rtol=0)

    for height, width in ((64, 96), (96, 64)):
        model.zero_grad(set_to_none=True)
        features = model(torch.randn(2, 3, height, width))
        assert tuple(features) == LEVELS
        for level, channels, stride in zip(LEVELS, CHANNELS, STRIDES):
            assert features[level].shape == (2, channels, height // stride, width // stride)
        sum(tensor.square().mean() for tensor in features.values()).backward()
        for parameter in (model.vision.trunk.patch_embed.proj.weight, model.projections[-1].weight):
            assert torch.isfinite(parameter.grad).all() and torch.count_nonzero(parameter.grad)
    assert tuple(model.vision.state_dict()) == tuple(state)
    print("PASS native SAM 3 modules load weights, align rectangular inputs, and backpropagate", flush=True)


def verify_config(options, scratch):
    cfg = config_for_sam3(scratch, options.weights)
    candidate = yaml.safe_load(cfg.dump())
    reference = yaml.safe_load(options.baseline_config.read_text())
    assert candidate["MODEL"]["WEIGHTS"] == ""
    assert candidate["MODEL"]["BACKBONE"]["NAME"] == "build_cafuser_sam3"
    stats = [127.5] * 3
    for key in ("PIXEL_MEAN", "PIXEL_STD"):
        assert candidate["MODEL"][key] == candidate["DATASETS"][key]["CAMERA"] == stats
    for config in (candidate, reference):
        config.pop("OUTPUT_DIR")
        config["MODEL"].pop("WEIGHTS")
        config["MODEL"]["BACKBONE"].pop("NAME")
        for key in ("PIXEL_MEAN", "PIXEL_STD"):
            config["MODEL"].pop(key)
            config["DATASETS"][key].pop("CAMERA")
    assert candidate == reference, "Unexpected differences from the DINOv3 configuration"
    verify_splits(options.splits)
    print("PASS DINOv3 training configuration and 1,500 training / 250 evaluation scenes", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-config", required=True, type=Path)
    parser.add_argument("--weights", required=True, type=Path)
    parser.add_argument("--splits", required=True, type=Path)
    options = parser.parse_args()
    os.environ.update(WANDB_MODE="disabled", WANDB_DISABLE_GIT="true",
                      WANDB_PROGRAM_RELPATH="train_sam3_four_100k.py")
    torch.set_num_threads(2)
    with TemporaryDirectory(dir="/tmp") as directory:
        scratch = Path(directory)
        verify_config(options, scratch)
        check_backbone(scratch)
