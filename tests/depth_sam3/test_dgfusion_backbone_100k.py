"""Check DGFusion ablation settings and camera order on actual MUSES scenes."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
import yaml

from test_dinov3_four_100k import check_camera
from train_dgfusion_100k import DGFusionTraining, SAM3_CORRECTED_LR, config_for_run
from train_swin_four_100k import verify_splits


def check_fusion(cfg):
    from dgfusion.modeling.modality_fusion.depth_token_guided_pca import DepthTokenGuidedFusionBlock

    settings = cfg.MODEL.FUSION
    pca, qc = settings.PCA, settings.QC
    sensors = [name for name in cfg.DATASETS.MODALITIES.ORDER if cfg.DATASETS.MODALITIES[name].LOAD]
    channels = 12
    torch.manual_seed(15)
    block = DepthTokenGuidedFusionBlock(
        channels, channels, pca.NHEAD[0], window_size=pca.WINDOW_SIZE,
        main_modality=sensors[0], secondary_modalities=sensors[1:], with_pad_mask=pca.WITH_PAD_MASK,
        cat_qc_to_primary_modality=qc.CAT_QC_TO_QUERY, cat_qc_to_secondary_modality=qc.CAT_QC_TO_KEY,
    ).eval()
    for height, width in ((7, 7), (7, 11), (9, 7), (9, 11)):
        sensors_at_pixel = {name: torch.randn(2, channels, height, width) for name in sensors}
        camera = sensors_at_pixel[sensors[0]]
        condition = torch.randn(2, 1, channels, requires_grad=True)
        depth = torch.randn_like(camera, requires_grad=True)
        inputs, masks = [], []
        token_hook = block.norm1[sensors[1]].register_forward_pre_hook(lambda _, args: inputs.append(args[0]))
        mask_hook = block.attn[sensors[1]].attn.register_forward_pre_hook(
            lambda _, args: masks.append(args[3] if len(args) > 3 else None),
        )
        fused = block(sensors_at_pixel, condition, depth)
        token_hook.remove()
        mask_hook.remove()
        torch.testing.assert_close(inputs[0], camera.flatten(2).transpose(1, 2))
        assert fused.shape == camera.shape and torch.isfinite(fused).all()
        mask = masks[0]
        window = pca.WINDOW_SIZE
        padded = ((height + window - 1) // window) * ((width + window - 1) // window) * window**2
        if padded != height * width:
            assert mask is not None and torch.isneginf(mask[:, 0]).sum() == padded - height * width
        for grad in torch.autograd.grad(fused.square().mean(), (depth, condition)):
            assert torch.isfinite(grad).all() and grad.count_nonzero()
        with torch.no_grad():
            assert not torch.allclose(fused, block(sensors_at_pixel, condition, depth * 3))
            assert not torch.allclose(fused, block(sensors_at_pixel, condition * 3, depth))
    print("PASS spatial tokens, depth and condition influence, and padded windows", flush=True)


def check(options):
    with TemporaryDirectory() as scratch:
        cfg = config_for_run(Path(scratch), options.weights, backbone=options.backbone, gpu_count=4)
        actual = yaml.safe_load(cfg.dump())
        reference = yaml.safe_load(options.baseline_config.read_text())
        expected_backbone = {
            "dinov3": "build_cafuser_dinov3_with_res5_norm",
            "sam3": "build_cafuser_sam3",
            "sam3_corrected": "build_cafuser_sam3",
        }
        assert actual["MODEL"]["BACKBONE"]["NAME"] == expected_backbone[options.backbone]
        assert actual["MODEL"]["WEIGHTS"] == ""
        for config in (actual, reference):
            config.pop("OUTPUT_DIR")
            config["MODEL"].pop("WEIGHTS")
            config["MODEL"]["BACKBONE"].pop("NAME")
        if options.backbone in ("sam3", "sam3_corrected"):
            for key in ("PIXEL_MEAN", "PIXEL_STD"):
                assert actual["MODEL"][key] == actual["DATASETS"][key]["CAMERA"] == [127.5] * 3
                for config in (actual, reference):
                    config["MODEL"].pop(key)
                    config["DATASETS"][key].pop("CAMERA")
        if options.backbone == "sam3_corrected":
            assert actual["SOLVER"]["BASE_LR"] == SAM3_CORRECTED_LR
            for config in (actual, reference):
                config["SOLVER"].pop("BASE_LR")
            check_fusion(cfg)
        assert actual == reference, "An ablation changed settings beyond its explicit overrides"
        verify_splits(options.splits)
        print("PASS baseline DGFusion settings and 1,500 / 250 MUSES splits", flush=True)
        check_camera(cfg, DGFusionTraining.train_mapper, "muses_panoptic_train", True)
        check_camera(cfg, DGFusionTraining.test_mapper, "muses_panoptic_val", False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backbone", required=True, choices=("dinov3", "sam3", "sam3_corrected"))
    parser.add_argument("--weights", required=True, type=Path)
    parser.add_argument("--splits", required=True, type=Path)
    parser.add_argument("--baseline-config", required=True, type=Path)
    torch.set_num_threads(2)
    check(parser.parse_args())
