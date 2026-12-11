"""Train four-sensor CAFuser with the original SAM 3 vision encoder."""

import os

from sam3_backbone import build_cafuser_sam3
from train_swin_four_100k import SwinTraining, config_for_run, main, run_training


GPU_COUNT = int(os.environ.get("CAFUSER_NUM_GPUS", "2"))
CAMERA_STATS = "[127.5, 127.5, 127.5]"


def config_for_sam3(output, weights):
    os.environ["CAFUSER_BACKBONE_WEIGHTS"] = str(weights.resolve())
    return config_for_run(
        output, "", gpu_count=GPU_COUNT,
        overrides=(
            "MODEL.BACKBONE.NAME", build_cafuser_sam3.__name__,
            "MODEL.PIXEL_MEAN", CAMERA_STATS,
            "MODEL.PIXEL_STD", CAMERA_STATS,
            "DATASETS.PIXEL_MEAN.CAMERA", CAMERA_STATS,
            "DATASETS.PIXEL_STD.CAMERA", CAMERA_STATS,
        ),
    )


def worker(options):
    cfg = config_for_sam3(options.output, options.weights)
    run_training(options, cfg, SwinTraining, "CAFuser SAM 3")


if __name__ == "__main__":
    main(worker, GPU_COUNT, __doc__)
