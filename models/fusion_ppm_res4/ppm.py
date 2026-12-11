import torch
from torch import nn
import torch.nn.functional as F


class PyramidPooling(nn.Module):

    def __init__(self, channels=768, bins=(1, 2, 3, 6)):
        super().__init__()

        reduced = channels // len(bins)

        self.stages = nn.ModuleList([
            nn.Sequential(
                nn.AdaptiveAvgPool2d(b),
                nn.Conv2d(channels, reduced, 1, bias=False),
                nn.GroupNorm(32, reduced),
                nn.ReLU(inplace=True),
            )
            for b in bins
        ])

        self.project = nn.Conv2d(
            channels + reduced * len(bins),
            channels,
            kernel_size=1,
        )

        # Initialize as an identity mapping
        nn.init.zeros_(self.project.weight)
        nn.init.zeros_(self.project.bias)

    def forward(self, x):

        h, w = x.shape[-2:]

        pooled = [
            F.interpolate(
                stage(x),
                size=(h, w),
                mode="bilinear",
                align_corners=False,
            )
            for stage in self.stages
        ]

        return x + self.project(
            torch.cat([x] + pooled, dim=1)
        )