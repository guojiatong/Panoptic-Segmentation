
import torch
import torch.nn as nn


class ConditionFiLM(nn.Module):

    def __init__(self, channels, cond_dim):
        super().__init__()

        self.channels = channels
        self.cond_dim = cond_dim

        self.proj = nn.Linear(cond_dim, 2 * channels)

        # Identity initialization
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, x, z):

        if x.ndim != 4 or x.shape[1] != self.channels:
            raise ValueError(f"Invalid feature shape: {x.shape}")

        if z.shape != (x.shape[0], self.cond_dim):
            raise ValueError(f"Invalid condition shape: {z.shape}")

        delta_gamma, beta = self.proj(z).chunk(2, dim=-1)

        delta_gamma = delta_gamma.to(x.dtype)[:, :, None, None]
        beta = beta.to(x.dtype)[:, :, None, None]

        return ((1.0 + delta_gamma) * x + beta).contiguous()


class MultiModalFiLM(nn.Module):

    def __init__(
        self,
        input_shapes,
        levels,
        modalities,
        main_modality,
        cond_dim,
    ):
        super().__init__()

        self.cond_dim = cond_dim

        auxiliary_modalities = [
            m for m in modalities
            if m != main_modality
        ]

        if not levels or not auxiliary_modalities:
            raise ValueError("FiLM requires levels and auxiliary modalities.")

        self.blocks = nn.ModuleDict({
            level: nn.ModuleDict({
                modality: ConditionFiLM(
                    channels=input_shapes[level].channels,
                    cond_dim=cond_dim,
                )
                for modality in auxiliary_modalities
            })
            for level in levels
        })

    def forward(self, features, q_condition):

        if q_condition.ndim != 3:
            raise ValueError("Expected condition tokens [B, N, D].")

        if q_condition.shape[-1] != self.cond_dim:
            raise ValueError("Invalid condition dimension.")

        # [B, N, 256] -> [B, 256]
        z = q_condition.mean(dim=1)

        # Copy dictionary structure without copying tensors
        out = {
            level: dict(maps)
            for level, maps in features.items()
        }

        for level, modules in self.blocks.items():

            for modality, film in modules.items():

                out[level][modality] = film(
                    features[level][modality],
                    z,
                )

        return out
