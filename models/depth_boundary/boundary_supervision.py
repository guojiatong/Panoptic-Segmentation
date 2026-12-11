"""Auxiliary panoptic-boundary regression adapted from project/train.py."""

import torch
from torch import distributed as dist, nn
from torch.nn import functional as F


STRIDE = 8
RADIUS = 2
LEVELS = ("res3", "res4", "res5")
LOSS_NAMES = ("loss_boundary",)


def pool_boundary_target(panoptic_ids, segments_info):
    """Keep label transitions and ignored pixels on the stride-eight feature grid."""
    valid = panoptic_ids.ne(0)
    for segment in segments_info:
        if segment.get("iscrowd", 0):
            valid &= panoptic_ids.ne(segment["id"])

    edges = torch.zeros_like(valid)
    horizontal = panoptic_ids[:, 1:].ne(panoptic_ids[:, :-1]) & valid[:, 1:] & valid[:, :-1]
    vertical = panoptic_ids[1:, :].ne(panoptic_ids[:-1, :]) & valid[1:, :] & valid[:-1, :]
    edges[:, 1:] |= horizontal
    edges[:, :-1] |= horizontal
    edges[1:, :] |= vertical
    edges[:-1, :] |= vertical

    # Pool before dilation so narrow segments are represented. Mark partial cells as padding.
    pooled = F.max_pool2d(torch.stack((edges, ~valid)).float(), STRIDE, ceil_mode=True).bool()
    if panoptic_ids.shape[0] % STRIDE:
        pooled[1, -1, :] = True
    if panoptic_ids.shape[1] % STRIDE:
        pooled[1, :, -1] = True
    return pooled


def dilate(mask):
    return F.max_pool2d(mask.float(), 2 * RADIUS + 1, stride=1, padding=RADIUS).bool()


def masked_boundary_mse(prediction, target, valid, *, sync=False):
    residual = (prediction.float() - target.float()).masked_fill(~valid, 0)
    count = valid.sum()
    scale = 1
    if sync and dist.is_initialized():
        dist.all_reduce(count)
        # DDP averages gradients across ranks. Match one global valid-pixel mean.
        scale = dist.get_world_size()
    return residual.square().sum() * scale / count.clamp_min(1)


class BoundarySupervision(nn.Module):
    loss_names = LOSS_NAMES

    def __init__(self, shapes, weight):
        super().__init__()
        if shapes[LEVELS[0]].stride != STRIDE:
            raise ValueError("Boundary targets require stride-eight res3 features")
        channels = 64
        self.projections = nn.ModuleList(
            nn.Sequential(
                nn.Conv2d(shapes[level].channels, channels, 1, bias=False),
                nn.BatchNorm2d(channels),
                nn.ReLU(),
            )
            for level in LEVELS
        )
        self.predictor = nn.Conv2d(len(LEVELS) * channels, 1, 3, padding=1)
        self.weight = weight

    def forward(self, features, samples):
        local, middle, deep = (project(features[level]) for project, level in zip(self.projections, LEVELS))
        height, width = local.shape[-2:]
        middle = F.interpolate(middle, (height, width), mode="bilinear", align_corners=False)
        deep = F.interpolate(deep, (height, width), mode="bilinear", align_corners=False)
        prediction = self.predictor(torch.cat((local, middle, deep), dim=1))

        target_edges, ignored = [], []
        for sample in samples:
            edge, invalid = sample["gt_panoptic_boundary"].to(prediction.device).unbind()
            h, w = edge.shape
            if h > height or w > width:
                raise ValueError(f"Boundary grid {(h, w)} exceeds prediction grid {(height, width)}")
            pad = (0, width - w, 0, height - h)
            target_edges.append(F.pad(edge, pad, value=False))
            ignored.append(F.pad(invalid, pad, value=True))

        target = dilate(torch.stack(target_edges).unsqueeze(1))
        valid = ~dilate(torch.stack(ignored).unsqueeze(1))
        loss = masked_boundary_mse(prediction, target, valid, sync=self.training)
        return {LOSS_NAMES[0]: self.weight * loss}
