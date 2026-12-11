"""Train the four-sensor DGFusion baseline or a backbone ablation for 100k iterations."""

import math
import os
import sys
from pathlib import Path

import torch

from train_swin_four_100k import GLOBAL_BATCH, LOGGER, LOSS_INTERVAL, MAX_ITER, SwinTraining, main, run_training

UPSTREAM = Path(__file__).resolve().parent / "DGFusion"
sys.path.insert(0, str(UPSTREAM))
import test_net as dgfusion_entry
from dgfusion import MUSESTestDatasetMapper, MUSESUnifiedDatasetMapper
from detectron2.utils import comm


GPU_COUNT = 2
PREFLIGHT_STEPS = 32
SAM3_CORRECTED_LR = 1e-4
CONFIG = UPSTREAM / "configs/muses/swin/dgfusion_swin_tiny_bs8_180k_muses_clre.yaml"
BACKBONES = {
    "swin_t": "Swin-T",
    "dinov3": "DINOv3",
    "sam3": "SAM 3",
    "sam3_corrected": "SAM 3 (corrected fusion)",
}

if Path(dgfusion_entry.__file__).resolve() != UPSTREAM / "test_net.py":
    raise ImportError(f"Expected the official DGFusion entry point in {UPSTREAM}")


def usable_amp_scale(scale):
    return math.isfinite(scale) and scale >= torch.finfo(torch.float32).tiny


class DGFusionTraining(SwinTraining):
    train_mapper = MUSESUnifiedDatasetMapper
    test_mapper = MUSESTestDatasetMapper

    def resume_or_load(self, resume=True):
        scaler = self._trainer.grad_scaler
        initial_scale = scaler.get_scale()
        super().resume_or_load(resume=resume)
        if not resume or not self.start_iter or not scaler.is_enabled():
            return

        state = scaler.state_dict()
        scale = state["scale"]
        if not usable_amp_scale(scale):
            # Unscaling gradients with an underflowed scale can produce NaNs.
            state.update(scale=initial_scale, _growth_tracker=0)
            scaler.load_state_dict(state)
            LOGGER.warning("Recovered AMP loss scale %g to %g at iteration %d", scale, initial_scale, self.start_iter)

    @classmethod
    def build_evaluator(cls, cfg, dataset_name, output_folder=None, inference_only=False):
        return dgfusion_entry.Tester.build_evaluator(
            cfg, dataset_name, output_folder, inference_only=inference_only,
        )


class CorrectedSAM3Training(DGFusionTraining):
    def check_fusion_updates(self):
        fusion = self.model.module.fusion_module
        for name in ("depth_proj", "weather_proj"):
            for level, projection in getattr(fusion, name).items():
                state = self.optimizer.state.get(projection.weight, {})
                moment = state.get("exp_avg_sq")
                if moment is None or not torch.isfinite(moment).all() or not moment.count_nonzero():
                    raise FloatingPointError(f"No finite optimizer signal in {name}.{level}")

    def run_step(self):
        super().run_step()
        completed = self.iter + 1
        scale = self._trainer.grad_scaler.get_scale()
        if not usable_amp_scale(scale):
            raise FloatingPointError(f"AMP loss scale reached {scale:g} at iteration {completed}")
        if completed == PREFLIGHT_STEPS:
            self.check_fusion_updates()
            if comm.is_main_process():
                LOGGER.info("Verified finite depth and condition projection gradients at all four feature levels")
        if comm.is_main_process() and (completed == PREFLIGHT_STEPS or completed % LOSS_INTERVAL == 0):
            state = next(iter(self.optimizer.state.values()), {})
            LOGGER.info("Iteration %d AMP scale %.5g, AdamW updates %d", completed, scale, int(state.get("step", 0)))


def config_for_run(output, weights, *, backbone="swin_t", gpu_count=GPU_COUNT):
    model_weights = str(weights)
    overrides = ()
    if backbone != "swin_t":
        os.environ["CAFUSER_BACKBONE_WEIGHTS"] = str(Path(weights).resolve())
        model_weights = ""
        if backbone == "dinov3":
            from backbones import build_cafuser_dinov3_with_res5_norm

            overrides = ("MODEL.BACKBONE.NAME", build_cafuser_dinov3_with_res5_norm.__name__)
        elif backbone in ("sam3", "sam3_corrected"):
            from train_sam3_four_100k import SAM3_OVERRIDES

            overrides = SAM3_OVERRIDES
            if backbone == "sam3_corrected":
                overrides += ("SOLVER.BASE_LR", str(SAM3_CORRECTED_LR))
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
    trainer = CorrectedSAM3Training if options.backbone == "sam3_corrected" else DGFusionTraining
    run_training(options, cfg, trainer, f"DGFusion {BACKBONES[options.backbone]}", preflight_steps=PREFLIGHT_STEPS)


def add_arguments(parser):
    parser.add_argument("--backbone", choices=BACKBONES, default="swin_t")
    parser.add_argument("--num-gpus", type=int, default=GPU_COUNT)


if __name__ == "__main__":
    main(worker, GPU_COUNT, __doc__, add_arguments=add_arguments)
