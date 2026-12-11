import os
import runpy
from pathlib import Path

import torch

torch.manual_seed(0)
torch.set_num_threads(4)

ppm_path = (
    Path(os.environ["REPO"])
    / "cafuser/modeling/ppm.py"
)

PyramidPooling = runpy.run_path(
    str(ppm_path)
)["PyramidPooling"]

for level, channels, h, w, expected in [
    ("res4", 384, 32, 64, 443520),
    ("res5", 768, 16, 32, 1771776),
]:

    ppm = PyramidPooling(
        channels=channels,
        bins=(1, 2, 3, 6),
    )

    x = torch.randn(2, channels, h, w)
    y = ppm(x)

    # Shape check
    assert y.shape == x.shape

    # Identity initialization check
    assert torch.equal(x, y)

    # Parameter count
    n = sum(p.numel() for p in ppm.parameters())
    assert n == expected, n

    optimizer = torch.optim.AdamW(
        ppm.parameters(),
        lr=1e-4,
    )

    target = torch.randn_like(x)

    for step in range(3):

        optimizer.zero_grad()

        y = ppm(x)
        loss = (y - target).square().mean()
        loss.backward()

        for name, p in ppm.named_parameters():
            assert p.grad is not None, name
            assert torch.isfinite(p.grad).all(), name

        optimizer.step()

    # Check projection update
    assert ppm.project.weight.abs().max().item() > 0

    # Check gradient propagation to pooling branches
    for stage in ppm.stages:
        assert stage[1].weight.grad.abs().max().item() > 0

    print(f"{level}: PASSED")
    print(f"  Shape: {tuple(y.shape)}")
    print(f"  Parameters: {n:,}")

print("All PPM tests passed.")