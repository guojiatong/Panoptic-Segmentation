"""Expose the original SAM 3 vision encoder and pyramid to CAFuser."""

from collections import OrderedDict
import os

import torch
from torch import nn
from torch.nn import functional as F
from detectron2.layers import ShapeSpec
from detectron2.modeling import BACKBONE_REGISTRY, Backbone

from backbones import CHANNELS, LEVELS, STRIDES


VISION_PREFIX = "detector.backbone.vision_backbone."
PATCH_SIZE = 14
NECK_CHANNELS = 256


def update_global_rope(attention, inputs):
    features = inputs[0]
    height, width = features.shape[1:3]
    grid = (height, width)
    if grid == attention.rope_grid and attention.freqs_cis.device == features.device:
        return
    # Keep the original SAM 3 coordinate scale while extending it to the image's grid.
    scale = attention.rope_pt_size[0] / attention.input_size[0] if attention.rope_interp else 1.0
    attention.freqs_cis = attention.compute_cis(
        end_x=width, end_y=height, scale_pos=scale,
    ).to(features.device)
    attention.rope_grid = grid


def load_vision_weights(vision, path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    state = checkpoint.get("model", checkpoint)
    model_state = vision.state_dict()
    vision_state = {
        key: state[VISION_PREFIX + key]
        for key in model_state
        if VISION_PREFIX + key in state
    }
    # Missing encoder or neck parameters should stop preflight.
    vision.load_state_dict(vision_state, strict=True)


class SAM3Backbone(Backbone):
    def __init__(self, vision, *, frozen=False):
        super().__init__()
        self.vision = vision
        for block in self.vision.trunk.blocks:
            # The upstream fused MLP is inference-only. Reuse its layers with autograd.
            block.mlp = nn.Sequential(OrderedDict(block.mlp.named_children()))
            attention = block.attn
            # RoPE is generated from the current grid. Keep it out of checkpoints.
            attention.register_buffer("freqs_cis", attention.freqs_cis, persistent=False)
            if block.window_size == 0:
                attention.rope_grid = attention.input_size
                attention.register_forward_pre_hook(update_global_rope)
        self.projections = nn.ModuleList(
            nn.Conv2d(NECK_CHANNELS, channels, kernel_size=1) for channels in CHANNELS
        )
        self.frozen = frozen
        if self.frozen:
            self.requires_grad_(False).eval()

    def train(self, mode=True):
        return super().train(False if self.frozen else mode)

    @property
    def size_divisibility(self):
        return STRIDES[-1]

    def output_shape(self):
        return {
            level: ShapeSpec(channels=channels, stride=stride)
            for level, channels, stride in zip(LEVELS, CHANNELS, STRIDES)
        }

    def forward(self, images):
        height, width = images.shape[-2:]
        # The coarsest SAM 3 level halves the patch grid, so pad to even patch counts.
        multiple = 2 * PATCH_SIZE
        pad_height = -height % multiple
        pad_width = -width % multiple
        padded = F.pad(images, (0, pad_width, 0, pad_height))
        encoded = self.vision.trunk(padded)[-1]
        features = {}
        for level, stride, neck, projection in zip(
            LEVELS, STRIDES, self.vision.convs, self.projections,
        ):
            feature = neck(encoded)
            # Sample CAFuser's stride grid in the padded SAM 3 feature map.
            rows = torch.arange(height // stride, device=feature.device, dtype=torch.float32)
            columns = torch.arange(width // stride, device=feature.device, dtype=torch.float32)
            y = (rows + 0.5) * (2 * stride / padded.shape[-2]) - 1
            x = (columns + 0.5) * (2 * stride / padded.shape[-1]) - 1
            yy, xx = torch.meshgrid(y, x, indexing="ij")
            grid = torch.stack((xx, yy), dim=-1).to(dtype=feature.dtype)
            aligned = F.grid_sample(
                feature, grid.unsqueeze(0).expand(feature.shape[0], -1, -1, -1),
                padding_mode="border", align_corners=False,
            )
            features[level] = projection(aligned)
        return features


def _build_sam3(*, frozen=False):
    from sam3.model_builder import _create_vit_backbone, _create_vit_neck

    # CAFuser computes its own positional features, so only use the SAM 3 vision trunk and neck.
    vision = _create_vit_neck(nn.Identity(), _create_vit_backbone())
    backbone = SAM3Backbone(vision, frozen=frozen)
    load_vision_weights(vision, os.environ["CAFUSER_BACKBONE_WEIGHTS"])
    return backbone


@BACKBONE_REGISTRY.register()
def build_cafuser_sam3(cfg, input_shape):
    return _build_sam3()


@BACKBONE_REGISTRY.register()
def build_frozen_cafuser_sam3(cfg, input_shape):
    return _build_sam3(frozen=True)
