"""DINOv3 ConvNeXt-Tiny adapter for the official CAFuser model."""

import os
from pathlib import Path

from detectron2.layers import ShapeSpec
from detectron2.modeling import BACKBONE_REGISTRY, Backbone
from torch import nn


LEVELS = ("res2", "res3", "res4", "res5")
STRIDES = (4, 8, 16, 32)
CHANNELS = (96, 192, 384, 768)


class DINOv3Backbone(Backbone):
    def __init__(self, weights, drop_path_rate, *, normalize_res5=False):
        super().__init__()
        import timm

        self.encoder = timm.create_model(
            "convnext_tiny.dinov3_lvd1689m",
            pretrained=True,
            pretrained_cfg_overlay={"file": str(weights), "hf_hub_id": None},
            features_only=True,
            out_indices=(0, 1, 2, 3),
            drop_path_rate=drop_path_rate,
        )
        if tuple(self.encoder.feature_info.channels()) != CHANNELS:
            raise ValueError("DINOv3 channel counts do not match the CAFuser pyramid")
        if tuple(self.encoder.feature_info.reduction()) != STRIDES:
            raise ValueError("DINOv3 strides do not match the CAFuser pyramid")
        self.res5_norm = None
        if normalize_res5:
            from safetensors import safe_open

            # timm's feature-only wrapper omits the pretrained head LayerNorm.
            self.res5_norm = nn.LayerNorm(CHANNELS[-1], eps=1e-6)
            with safe_open(str(weights), framework="pt", device="cpu") as checkpoint:
                self.res5_norm.load_state_dict({
                    "weight": checkpoint.get_tensor("head.norm.weight"),
                    "bias": checkpoint.get_tensor("head.norm.bias"),
                })

    @property
    def size_divisibility(self):
        return 32

    def output_shape(self):
        return {
            level: ShapeSpec(channels=channels, stride=stride)
            for level, channels, stride in zip(LEVELS, CHANNELS, STRIDES)
        }

    def forward(self, images):
        features = dict(zip(LEVELS, self.encoder(images)))
        if self.res5_norm is not None:
            tokens = features["res5"].permute(0, 2, 3, 1)
            features["res5"] = self.res5_norm(tokens).permute(0, 3, 1, 2).contiguous()
        return features


@BACKBONE_REGISTRY.register()
def build_cafuser_dinov3(cfg, input_shape):
    return DINOv3Backbone(
        Path(os.environ["CAFUSER_BACKBONE_WEIGHTS"]), cfg.MODEL.SWIN.DROP_PATH_RATE
    )


@BACKBONE_REGISTRY.register()
def build_cafuser_dinov3_with_res5_norm(cfg, input_shape):
    return DINOv3Backbone(
        Path(os.environ["CAFUSER_BACKBONE_WEIGHTS"]),
        cfg.MODEL.SWIN.DROP_PATH_RATE,
        normalize_res5=True,
    )
