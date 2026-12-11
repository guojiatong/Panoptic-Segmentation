"""Check DGFusion ablation settings and camera order on actual MUSES scenes."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
import yaml

from test_dinov3_four_100k import check_camera
from train_dgfusion_100k import DGFusionTraining, config_for_run
from train_swin_four_100k import verify_splits


def check(options):
    with TemporaryDirectory() as scratch:
        cfg = config_for_run(Path(scratch), options.weights, backbone=options.backbone, gpu_count=4)
        actual = yaml.safe_load(cfg.dump())
        reference = yaml.safe_load(options.baseline_config.read_text())
        expected_backbone = {
            "dinov3": "build_cafuser_dinov3_with_res5_norm",
            "sam3": "build_cafuser_sam3",
        }
        assert actual["MODEL"]["BACKBONE"]["NAME"] == expected_backbone[options.backbone]
        assert actual["MODEL"]["WEIGHTS"] == ""
        for config in (actual, reference):
            config.pop("OUTPUT_DIR")
            config["MODEL"].pop("WEIGHTS")
            config["MODEL"]["BACKBONE"].pop("NAME")
        if options.backbone == "sam3":
            for key in ("PIXEL_MEAN", "PIXEL_STD"):
                assert actual["MODEL"][key] == actual["DATASETS"][key]["CAMERA"] == [127.5] * 3
                for config in (actual, reference):
                    config["MODEL"].pop(key)
                    config["DATASETS"][key].pop("CAMERA")
        assert actual == reference, "An ablation changed settings beyond its backbone and RGB normalization"
        verify_splits(options.splits)
        print("PASS baseline DGFusion settings and 1,500 / 250 MUSES splits", flush=True)
        check_camera(cfg, DGFusionTraining.train_mapper, "muses_panoptic_train", True)
        check_camera(cfg, DGFusionTraining.test_mapper, "muses_panoptic_val", False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backbone", required=True, choices=("dinov3", "sam3"))
    parser.add_argument("--weights", required=True, type=Path)
    parser.add_argument("--splits", required=True, type=Path)
    parser.add_argument("--baseline-config", required=True, type=Path)
    torch.set_num_threads(2)
    check(parser.parse_args())
