"""Train the published four-sensor MUSES DGFusion configuration for 100k iterations."""

import os
import sys
from pathlib import Path

from train_swin_four_100k import GLOBAL_BATCH, MAX_ITER, SwinTraining, main, run_training

UPSTREAM = Path(__file__).resolve().parent / "DGFusion"
sys.path.insert(0, str(UPSTREAM))
import test_net as dgfusion_entry
from dgfusion import MUSESTestDatasetMapper, MUSESUnifiedDatasetMapper


GPU_COUNT = int(os.environ.get("DGFUSION_NUM_GPUS", "2"))
CONFIG = UPSTREAM / "configs/muses/swin/dgfusion_swin_tiny_bs8_180k_muses_clre.yaml"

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


def config_for_run(output, weights):
    args = dgfusion_entry.default_argument_parser().parse_args([
        "--num-gpus", str(GPU_COUNT), "--config-file", str(CONFIG),
        "MODEL.IS_TRAIN", "True", "MODEL.WEIGHTS", str(weights),
        "MODEL.TEST.DEPTH_ON", "False", "MODEL.TEST.SEMANTIC_ON", "True",
        "OUTPUT_DIR", str(output),
        "SOLVER.MAX_ITER", str(MAX_ITER), "SOLVER.IMS_PER_BATCH", str(GLOBAL_BATCH),
    ])
    args.inference_only = False
    return dgfusion_entry.setup(args)


def worker(options):
    cfg = config_for_run(options.output, options.weights)
    run_training(options, cfg, DGFusionTraining, "DGFusion")


if __name__ == "__main__":
    main(worker, GPU_COUNT, __doc__)
