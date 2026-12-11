"""Exact CAFuser Swin-T with disposable RGB/LiDAR semantic pretraining heads.

This source-stage auxiliary decoder is not the full CAFuser fusion/panoptic model.
Only backbone.* tensors are exported for the unchanged MUSES target model.
"""
import importlib.util
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import torch
from torch import nn
from torch.nn import functional as F
import yaml

WORK = Path(os.environ.get("JOINT_WORK", Path(__file__).resolve().parent))
REPO = Path(os.environ["TRANSFER_REPO"])
DOMAINS = ("deliver", "kitti")
CLASSES = {"deliver": 25, "kitti": 19}


def namespace(value):
    return SimpleNamespace(**{k: namespace(v) for k, v in value.items()}) if isinstance(value, dict) else value


def build_backbone():
    from detectron2.modeling import BACKBONE_REGISTRY
    if "D2SwinTransformer" not in BACKBONE_REGISTRY:
        name = "_joint_cafuser_swin"
        spec = importlib.util.spec_from_file_location(name, REPO / "OneFormer/oneformer/modeling/backbone/swin.py")
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    config = namespace(yaml.safe_load((WORK / "reference/configs/cafuser_swin_four_100k.resolved.yaml").read_text()))
    model = BACKBONE_REGISTRY.get("D2SwinTransformer")(config, None)
    assert len(model.state_dict()) == 189
    assert all(parameter.requires_grad for parameter in model.parameters())
    return model


def conv_block(cin, cout, kernel=3):
    return nn.Sequential(nn.Conv2d(cin, cout, kernel, padding=kernel // 2, bias=False),
                         nn.GroupNorm(32, cout), nn.GELU())


class JointSemanticModel(nn.Module):
    def __init__(self, width=128):
        super().__init__()
        self.backbone = build_backbone()
        channels = {"res2": 96, "res3": 192, "res4": 384, "res5": 768}
        self.fusion = nn.ModuleDict({key: conv_block(2 * value, width, 1)
                                    for key, value in channels.items()})
        self.smoothing = nn.ModuleDict({key: conv_block(width, width) for key in channels})
        self.heads = nn.ModuleDict({domain: nn.Sequential(
            conv_block(width, width), nn.Dropout2d(0.1), nn.Conv2d(width, count, 1))
            for domain, count in CLASSES.items()})

    def forward(self, rgb, lidar, domain):
        if domain not in CLASSES:
            raise ValueError(domain)
        assert rgb.shape == lidar.shape and rgb.ndim == 4 and rgb.shape[1] == 3
        batch, _, height, width = rgb.shape
        pad = (0, (-width) % 32, 0, (-height) % 32)
        inputs = torch.stack((F.pad(rgb, pad), F.pad(lidar, pad)), dim=1).flatten(0, 1)
        features = self.backbone(inputs)
        output = None
        for key in ("res5", "res4", "res3", "res2"):
            feature = features[key]
            feature = feature.reshape(batch, 2, *feature.shape[1:]).flatten(1, 2)
            lateral = self.fusion[key](feature)
            if output is not None:
                lateral = lateral + F.interpolate(output, lateral.shape[-2:], mode="bilinear", align_corners=False)
            output = self.smoothing[key](lateral)
        logits = self.heads[domain](output)
        padded_size = (height + pad[3], width + pad[1])
        logits = F.interpolate(logits, padded_size, mode="bilinear", align_corners=False)
        return logits[:, :, :height, :width]


def initialize_imagenet(model, weights):
    """Use the same converted checkpoint and suffix matching as the team baseline."""
    from detectron2.checkpoint import DetectionCheckpointer

    class AuditedCheckpointer(DetectionCheckpointer):
        def _load_model(self, checkpoint):
            result = super()._load_model(checkpoint)
            self.incompatible = result
            return result

    holder = nn.Module()
    holder.backbone = model.backbone
    loader = AuditedCheckpointer(holder)
    loader.load(str(weights))
    missing = set(loader.incompatible.missing_keys)
    expected_missing = {f"backbone.norm{level}.{kind}" for level in range(4) for kind in ("weight", "bias")}
    if missing - expected_missing or loader.incompatible.incorrect_shapes:
        raise RuntimeError(f"Unexpected ImageNet mismatch: {loader.incompatible}")
    if len(holder.state_dict()) - len(missing) < 180:
        raise RuntimeError("Too few ImageNet backbone tensors matched")
    for key, value in holder.state_dict().items():
        if value.is_floating_point() and not torch.isfinite(value).all():
            raise RuntimeError(f"Nonfinite initialization tensor: {key}")
    return {"scheme": "team converter + DetectionCheckpointer suffix matching",
            "backbone_entries": len(holder.state_dict()),
            "loaded_entries": len(holder.state_dict()) - len(missing),
            "missing_output_norms": sorted(missing),
            "unexpected_keys": sorted(loader.incompatible.unexpected_keys)}


def build_optimizer(model, base_lr=1e-4, weight_decay=0.05):
    """Team nominal grouping; safely supports alternating unused semantic heads."""
    groups = []
    seen = set()
    norm_types = (nn.LayerNorm, nn.GroupNorm, nn.BatchNorm1d, nn.BatchNorm2d, nn.SyncBatchNorm)
    for module_name, module in model.named_modules():
        for name, parameter in module.named_parameters(recurse=False):
            if id(parameter) in seen or not parameter.requires_grad:
                continue
            seen.add(id(parameter))
            decay = weight_decay
            if isinstance(module, norm_types + (nn.Embedding,)) or "relative_position_bias_table" in name or "absolute_pos_embed" in name:
                decay = 0.0
            lr = base_lr * (0.1 if module_name == "backbone" or module_name.startswith("backbone.") else 1.0)
            groups.append({"params": [parameter], "lr": lr, "weight_decay": decay})
    return torch.optim.AdamW(groups, lr=base_lr)


class PolynomialSchedule:
    """Iteration-based polynomial schedule; AMP-skipped attempts still consume budget."""
    def __init__(self, optimizer, max_iter, power=0.9):
        self.optimizer = optimizer
        self.max_iter = max_iter
        self.power = power
        self.base_lrs = [group["lr"] for group in optimizer.param_groups]
        self.completed = 0

    def step(self, completed):
        self.completed = completed
        factor = max(0.0, 1.0 - completed / self.max_iter) ** self.power
        for group, lr in zip(self.optimizer.param_groups, self.base_lrs):
            group["lr"] = lr * factor

    def state_dict(self):
        return {"max_iter": self.max_iter, "power": self.power,
                "base_lrs": self.base_lrs, "completed": self.completed}

    def load_state_dict(self, state):
        assert state["max_iter"] == self.max_iter and state["power"] == self.power
        self.base_lrs = state["base_lrs"]
        self.step(state["completed"])
