"""Train four-sensor CAFuser with RGB camera input and normalized DINOv3 res5 features."""

import os

from backbones import build_cafuser_dinov3_with_res5_norm
from train_swin_four_100k import SwinTraining, config_for_run, main, run_training


GPU_COUNT = 2


def config_for_dinov3(output, weights):
    os.environ["CAFUSER_BACKBONE_WEIGHTS"] = str(weights.resolve())
    return config_for_run(
        output, "", gpu_count=GPU_COUNT,
        overrides=("MODEL.BACKBONE.NAME", build_cafuser_dinov3_with_res5_norm.__name__),
    )


def worker(options):
    cfg = config_for_dinov3(options.output, options.weights)
    run_training(options, cfg, SwinTraining, "CAFuser DINOv3")


if __name__ == "__main__":
    main(worker, GPU_COUNT, __doc__)
