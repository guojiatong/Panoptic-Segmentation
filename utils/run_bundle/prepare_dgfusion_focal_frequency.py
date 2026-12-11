"""Prepare a fresh SCC run directory from the existing DGFusion radar/event run."""

import argparse
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory


BASELINE_FILES = (
    "DGFUSION_COMMIT",
    "plateau_training.py",
    "run_dgfusion_100k.qsub",
    "train_ablation.py",
    "train_dgfusion_100k.py",
    "train_swin_four_100k.py",
)


def prepare(baseline, destination):
    bundle = Path(__file__).resolve().parent
    patch = bundle / "dgfusion_focal_frequency.patch"
    fusion_patch = bundle / "dgfusion_spatial_fusion.patch"
    with TemporaryDirectory(prefix=".dgfusion-frequency-", dir=destination.parent) as scratch:
        stage = Path(scratch) / "run_code"
        shutil.copytree(
            baseline / "DGFusion", stage / "DGFusion",
            ignore=shutil.ignore_patterns(".git", "__pycache__", "*.pyc"),
        )
        for name in BASELINE_FILES:
            shutil.copy2(baseline / name, stage / name)
        subprocess.run(["git", "apply", str(patch)], cwd=stage, check=True)
        dgfusion = stage / "DGFusion"
        fusion_present = subprocess.run(
            ["git", "apply", "--reverse", "--check", str(fusion_patch)],
            cwd=dgfusion, capture_output=True,
        )
        if fusion_present.returncode:
            subprocess.run(["git", "apply", str(fusion_patch)], cwd=dgfusion, check=True)
        shutil.copy2(patch, stage)
        shutil.copy2(fusion_patch, stage)
        shutil.copy2(bundle / "test_dgfusion_focal_frequency.py", stage)
        (stage / "logs").mkdir()

        destination.mkdir()
        try:
            stage.rename(destination)
        except OSError:
            destination.rmdir()
            raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path, help="Existing SCC radar/event run directory")
    parser.add_argument("destination", type=Path, help="New run directory in an existing parent directory")
    args = parser.parse_args()
    baseline = args.baseline.resolve(strict=True)
    destination = args.destination.parent.resolve(strict=True) / args.destination.name
    if destination == baseline or baseline in destination.parents:
        parser.error("the destination must be outside the existing baseline")
    if destination.exists() or destination.is_symlink():
        parser.error(f"the destination already exists: {destination}")
    prepare(baseline, destination)
    print(f"Prepared {destination / 'run_dgfusion_100k.qsub'}")
