"""Training-only DGFusion heads for projected radar returns and event polarities."""

import torch
from torch import nn
from torch.nn import functional as F


ACTIVITY_STRIDE = 8
LOSS_NAMES = ("loss_radar_activity", "loss_event_activity")


def pool_activity(activity):
    # Nearest-neighbor augmentation has already aligned all four planes with RGB.
    # A positive in even one pixel survives in the stride-eight prediction cell.
    return F.max_pool2d(activity.float(), ACTIVITY_STRIDE, ceil_mode=True).bool()


def balanced_bce(logits, target, valid):
    """Average present/absent losses per channel, excluding padding and missing RGB."""
    pointwise = F.binary_cross_entropy_with_logits(logits.float(), target.float(), reduction="none")
    positive = target & valid
    negative = ~target & valid
    axes = (0, 2, 3)
    npos = positive.sum(axes)
    nneg = negative.sum(axes)
    pos_loss = (pointwise * positive).sum(axes) / npos.clamp_min(1)
    neg_loss = (pointwise * negative).sum(axes) / nneg.clamp_min(1)
    groups = npos.gt(0).int() + nneg.gt(0).int()
    return ((pos_loss + neg_loss) / groups.clamp_min(1)).mean()


class ActivityHead(nn.Module):
    def __init__(self, shapes, channels):
        super().__init__()
        self.local = nn.Conv2d(shapes["res3"].channels, channels, 1)
        self.context = nn.Conv2d(shapes["res5"].channels, channels, 1)

    def forward(self, features):
        local = self.local(features["res3"]["CAMERA"])
        context = self.context(features["res5"]["CAMERA"])
        return local + F.interpolate(context, size=local.shape[-2:], mode="bilinear", align_corners=False)


class SensorActivityHeads(nn.Module):
    loss_names = LOSS_NAMES

    def __init__(self, shapes, cfg):
        super().__init__()
        if shapes["res3"].stride != ACTIVITY_STRIDE:
            raise ValueError("Sensor activity targets require stride-eight res3 features")
        self.radar = ActivityHead(shapes, 1)
        self.event = ActivityHead(shapes, 2)
        self.radar_weight = cfg.RADAR_WEIGHT
        self.event_weight = cfg.EVENT_WEIGHT

    def forward(self, features, samples):
        radar = self.radar(features)
        event = self.event(features)
        height, width = radar.shape[-2:]
        labels = []
        for sample in samples:
            target = sample["gt_sensor_activity"].to(radar.device)
            h, w = target.shape[-2:]
            if target.dtype != torch.bool or target.size(0) != 4 or h > height or w > width:
                raise ValueError(f"Invalid sensor activity target {target.shape} for grid {(height, width)}")
            labels.append(F.pad(target, (0, width - w, 0, height - h)))
        labels = torch.stack(labels)
        radar_target, event_target, valid = labels.split((1, 2, 1), dim=1)
        return {
            LOSS_NAMES[0]: self.radar_weight * balanced_bce(radar, radar_target, valid),
            LOSS_NAMES[1]: self.event_weight * balanced_bce(event, event_target, valid),
        }
