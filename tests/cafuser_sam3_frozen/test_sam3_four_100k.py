"""Check the SAM 3 feature adapter and CAFuser training configuration on CPU."""

import argparse
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch
import yaml
from torch import nn

from backbones import CHANNELS, LEVELS, STRIDES
from sam3_backbone import SAM3Backbone, VISION_PREFIX, load_vision_weights
from train_sam3_four_100k import config_for_sam3
from train_swin_four_100k import SwinTraining, verify_splits
from detectron2.modeling import build_backbone
from sam3.model.vitdet import ViT
from sam3.model_builder import _create_vit_neck


def check_backbone(scratch, frozen_cfg=None):
    # Exercise Meta's actual trunk and neck at a smaller width and depth.
    def small_trunk():
        return ViT(
            img_size=112, pretrain_img_size=56, patch_size=14, embed_dim=32,
            depth=2, num_heads=4, mlp_ratio=2, use_rope=True, use_interp_rope=True,
            window_size=4, global_att_blocks=(1,), rel_pos_blocks=(),
            retain_cls_token=False, ln_pre=True, bias_patch_embed=False,
        )

    def build_small():
        return SAM3Backbone(_create_vit_neck(nn.Identity(), small_trunk()))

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

    if frozen_cfg is not None:
        with patch.dict(os.environ, {"CAFUSER_BACKBONE_WEIGHTS": str(checkpoint)}):
            with patch("sam3.model_builder._create_vit_backbone", small_trunk):
                backbone = build_backbone(frozen_cfg)
        head = nn.Conv2d(CHANNELS[-1], 1, kernel_size=1)
        model = nn.ModuleDict({"backbone": backbone, "head": head}).train()
        assert head.training and all(not module.training for module in backbone.modules())
        assert all(not parameter.requires_grad for parameter in backbone.parameters())
        optimizer = SwinTraining.build_optimizer(frozen_cfg, model)
        assert {id(p) for group in optimizer.param_groups for p in group["params"]} == {
            id(p) for p in head.parameters()
        }
        original = {key: tensor.clone() for key, tensor in backbone.state_dict().items()}
        head_weight = head.weight.detach().clone()
        head(backbone(torch.randn(2, 3, 64, 96))[LEVELS[-1]]).square().mean().backward()
        optimizer.step()
        assert not torch.equal(head_weight, head.weight)
        assert all(parameter.grad is None for parameter in backbone.parameters())
        for key, tensor in backbone.state_dict().items():
            torch.testing.assert_close(tensor, original[key], atol=0, rtol=0)
        print("PASS frozen SAM 3 stays in eval mode, receives no gradients, and stays unchanged after AdamW", flush=True)


def verify_config(options, scratch):
    cfg = config_for_sam3(scratch, options.weights, freeze_backbone=options.freeze_backbone)
    candidate = yaml.safe_load(cfg.dump())
    reference = yaml.safe_load(options.baseline_config.read_text())
    assert candidate["MODEL"]["WEIGHTS"] == ""
    builder = "build_frozen_cafuser_sam3" if options.freeze_backbone else "build_cafuser_sam3"
    assert candidate["MODEL"]["BACKBONE"]["NAME"] == builder
    stats = [127.5] * 3
    for key in ("PIXEL_MEAN", "PIXEL_STD"):
        assert candidate["MODEL"][key] == candidate["DATASETS"][key]["CAMERA"] == stats
    for config in (candidate, reference):
        config.pop("OUTPUT_DIR")
    if options.freeze_backbone:
        assert reference["MODEL"]["BACKBONE"]["NAME"] == "build_cafuser_sam3"
        reference["MODEL"]["BACKBONE"]["NAME"] = builder
    else:
        for config in (candidate, reference):
            config["MODEL"].pop("WEIGHTS")
            config["MODEL"]["BACKBONE"].pop("NAME")
            for key in ("PIXEL_MEAN", "PIXEL_STD"):
                config["MODEL"].pop(key)
                config["DATASETS"][key].pop("CAMERA")
    assert candidate == reference, "Unexpected changes to the reference training configuration"
    verify_splits(options.splits)
    print("PASS expected training configuration and 1,500 training / 250 evaluation scenes", flush=True)
    return cfg


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-config", required=True, type=Path)
    parser.add_argument("--weights", required=True, type=Path)
    parser.add_argument("--splits", required=True, type=Path)
    parser.add_argument("--freeze-backbone", action="store_true")
    options = parser.parse_args()
    os.environ.update(WANDB_MODE="disabled", WANDB_DISABLE_GIT="true",
                      WANDB_PROGRAM_RELPATH="train_sam3_four_100k.py")
    torch.set_num_threads(2)
    with TemporaryDirectory(dir="/tmp") as directory:
        scratch = Path(directory)
        cfg = verify_config(options, scratch)
        check_backbone(scratch, frozen_cfg=cfg if options.freeze_backbone else None)
