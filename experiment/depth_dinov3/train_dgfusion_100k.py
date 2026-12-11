"""Train the four-sensor DGFusion baseline or a backbone ablation for 100k iterations."""

import os
import sys
from pathlib import Path

from train_swin_four_100k import GLOBAL_BATCH, MAX_ITER, SwinTraining, main, run_training

UPSTREAM = Path(__file__).resolve().parent / "DGFusion"
sys.path.insert(0, str(UPSTREAM))
import test_net as dgfusion_entry
from dgfusion import MUSESTestDatasetMapper, MUSESUnifiedDatasetMapper


GPU_COUNT = 2
CONFIG = UPSTREAM / "configs/muses/swin/dgfusion_swin_tiny_bs8_180k_muses_clre.yaml"
BACKBONES = {"swin_t": "Swin-T", "dinov3": "DINOv3", "sam3": "SAM 3"}

if Path(dgfusion_entry.__file__).resolve() != UPSTREAM / "test_net.py":
    raise ImportError(f"Expected the official DGFusion entry point in {UPSTREAM}")


class DGFusionTraining(SwinTraining):
    train_mapper = MUSESUnifiedDatasetMapper
    test_mapper = MUSESTestDatasetMapper

    @classmethod
    def build_evaluator(cls, cfg, dataset_name, output_folder=None, inference_only=False):
        return dgfusion_entry.Tester.build_evaluator(
            cfg, dataset_name, output_folder, inference_only=inference_only,
        )


def config_for_run(output, weights, *, backbone="swin_t", gpu_count=GPU_COUNT):
    model_weights = str(weights)
    overrides = ()
    if backbone != "swin_t":
        os.environ["CAFUSER_BACKBONE_WEIGHTS"] = str(Path(weights).resolve())
        model_weights = ""
        if backbone == "dinov3":
            from backbones import build_cafuser_dinov3_with_res5_norm

            overrides = ("MODEL.BACKBONE.NAME", build_cafuser_dinov3_with_res5_norm.__name__)
        elif backbone == "sam3":
            from train_sam3_four_100k import SAM3_OVERRIDES

            overrides = SAM3_OVERRIDES
        else:
            raise ValueError(f"Unknown DGFusion backbone {backbone!r}")

    args = dgfusion_entry.default_argument_parser().parse_args([
        "--num-gpus", str(gpu_count), "--config-file", str(CONFIG),
        "MODEL.IS_TRAIN", "True", "MODEL.WEIGHTS", model_weights,
        "MODEL.TEST.DEPTH_ON", "False", "MODEL.TEST.SEMANTIC_ON", "True",
        "OUTPUT_DIR", str(output),
        "SOLVER.MAX_ITER", str(MAX_ITER), "SOLVER.IMS_PER_BATCH", str(GLOBAL_BATCH),
        *overrides,
    ])
    args.inference_only = False
    return dgfusion_entry.setup(args)


def worker(options):
    cfg = config_for_run(
        options.output, options.weights, backbone=options.backbone, gpu_count=options.num_gpus,
    )
    run_training(
        options, cfg, DGFusionTraining, f"DGFusion {BACKBONES[options.backbone]}", preflight_steps=32,
    )


def add_arguments(parser):
    parser.add_argument("--backbone", choices=BACKBONES, default="swin_t")
    parser.add_argument("--num-gpus", type=int, default=GPU_COUNT)


if __name__ == "__main__":
    main(worker, GPU_COUNT, __doc__, add_arguments=add_arguments)
