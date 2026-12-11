"""Shared MUSES support: unchanged team recipe and tested worker cleanup."""
import argparse
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import sys

import transfer_runtime
import torch

WORK = Path(os.environ["TRANSFER_WORK"])
REPO = Path(os.environ["TRANSFER_REPO"])
REFERENCE = WORK / "reference"
os.chdir(REPO)
sys.path.insert(0, str(REFERENCE / "scripts"))
import train_swin_four_100k as recipe


class ManagedSwinTraining(recipe.SwinTraining):
    @classmethod
    def build_train_loader(cls, cfg):
        from detectron2.data.common import AspectRatioGroupedDataset
        loader = super().build_train_loader(cfg)
        assert isinstance(loader, AspectRatioGroupedDataset)
        loader.dataset = transfer_runtime.ManagedLoader(loader.dataset)
        return loader


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def assert_equal(actual, expected, path="state"):
    if torch.is_tensor(expected):
        assert torch.equal(actual.detach().cpu(), expected.cpu()), path
    elif isinstance(expected, dict):
        assert set(actual) == set(expected), path
        for key in expected:
            assert_equal(actual[key], expected[key], f"{path}.{key}")
    elif isinstance(expected, (tuple, list)):
        assert len(actual) == len(expected), path
        for index, (a, b) in enumerate(zip(actual, expected)):
            assert_equal(a, b, f"{path}[{index}]")
    else:
        assert actual == expected, path


def verify_backbone(trainer, weights):
    saved = torch.load(weights, map_location="cpu", weights_only=True)["model"]
    actual = {"backbone." + key: value
              for key, value in trainer.model.module.backbone.state_dict().items()}
    assert_equal(actual, saved, "source backbone")
    recipe.LOGGER.info("Exact source backbone loading: PASS")


def verify_config(cfg):
    import yaml
    actual = yaml.safe_load(cfg.dump())
    reference = yaml.safe_load(
        (REFERENCE / "configs/cafuser_swin_four_100k.resolved.yaml").read_text())
    # These are the only intended differences from the team's saved config.
    for config in (actual, reference):
        config["MODEL"].pop("WEIGHTS", None)
        config.pop("OUTPUT_DIR", None)
    assert_equal(actual, reference, "team config")


def close_loader(trainer):
    # Finish already-prefetched transfers before destroying the infinite iterator.
    trainer._trainer.data_loader.dataset.close()
    iterator = trainer._trainer._data_loader_iter
    if hasattr(iterator, "close"):
        iterator.close()
    elif hasattr(iterator, "_shutdown_workers"):
        iterator._shutdown_workers()
    trainer._trainer._data_loader_iter = None
    gc.collect()
