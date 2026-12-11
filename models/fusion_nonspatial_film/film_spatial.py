
import torch
from torch import nn


class SpatialFiLM(nn.Module):

    def __init__(self, channels, cond_dim=256):
        super().__init__()

        self.channels = channels

        # Spatial conditioning from LiDAR.
        # [B, C, H, W] -> [B, 2C, H, W]
        self.lidar_proj = nn.Conv2d(
            in_channels=channels,
            out_channels=2 * channels,
            kernel_size=1,
            bias=False,
        )

        # Global conditioning from condition token.
        # [B, 256] -> [B, 2C]
        self.condition_proj = nn.Linear(
            cond_dim,
            2 * channels,
            bias=True,
        )

        # Identity initialization.
        nn.init.zeros_(self.lidar_proj.weight)
        nn.init.zeros_(self.condition_proj.weight)
        nn.init.zeros_(self.condition_proj.bias)

    def forward(self, rgb, lidar, condition):

        if rgb.shape != lidar.shape:
            raise ValueError(
                f"RGB and LiDAR shapes differ: "
                f"{rgb.shape} vs {lidar.shape}"
            )

        # Local non-spatial parameters.
        # spatial = self.lidar_proj(lidar)
        spatial = self.lidar_proj(lidar.mean(dim=(2, 3), keepdim=True))

        # Global environment parameters.
        global_context = self.condition_proj(condition)
        global_context = global_context[:, :, None, None]

        # Broadcasting:
        # [B, 2C, H, W] + [B, 2C, 1, 1]
        params = spatial + global_context

        gamma, beta = params.chunk(2, dim=1)

        gamma = gamma.to(rgb.dtype)
        beta = beta.to(rgb.dtype)

        # Residual affine modulation.
        return (1.0 + gamma) * rgb + beta


class MultiModalFiLM(nn.Module):

    def __init__(
        self,
        input_shapes,
        levels,
        modalities,
        main_modality="CAMERA",
        cond_dim=256,
    ):
        super().__init__()

        self.levels = list(levels)
        self.modalities = list(modalities)
        self.main_modality = main_modality
        self.cond_dim = cond_dim

        if "LIDAR" not in self.modalities:
            raise ValueError("LiDAR input is required")

        self.blocks = nn.ModuleDict()

        for level in self.levels:

            channels = input_shapes[level].channels

            self.blocks[level] = nn.ModuleDict({
                main_modality: SpatialFiLM(
                    channels=channels,
                    cond_dim=cond_dim,
                )
            })

    def forward(self, features, q_condition):

        # Global weather and lighting context.
        if q_condition.ndim == 3:
            condition = q_condition.mean(dim=1)

        elif q_condition.ndim == 2:
            condition = q_condition

        else:
            raise ValueError(
                f"Unexpected condition shape: "
                f"{q_condition.shape}"
            )

        # Preserve original feature dictionary.
        output = dict(features)

        for level in self.levels:

            output[level] = dict(features[level])

            rgb = features[level][self.main_modality]
            lidar = features[level]["LIDAR"]

            # Only RGB is modulated.
            output[level][self.main_modality] = (
                self.blocks[level][self.main_modality](
                    rgb,
                    lidar,
                    condition,
                )
            )

        return output
