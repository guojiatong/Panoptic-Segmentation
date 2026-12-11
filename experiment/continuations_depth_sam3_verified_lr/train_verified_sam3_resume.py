"""Verify the saved learning-rate state before the 60k SAM 3 restart."""

import json
from pathlib import Path

from detectron2.utils import comm
import train_dgfusion_100k as recipe


class VerifiedSAM3Training(recipe.CorrectedSAM3Training):
    def resume_or_load(self, resume=True):
        super().resume_or_load(resume=resume)
        if not resume:
            return

        record = Path(self.cfg.OUTPUT_DIR).parent / "resume_state.json"
        saved = json.loads(record.read_text())
        rates = [float(group["lr"]) for group in self.optimizer.param_groups]
        if self.start_iter != saved["completed_iteration"]:
            raise RuntimeError("Training did not resume at the recorded checkpoint iteration")
        if self.scheduler.last_epoch != saved["scheduler_iteration"] or self.scheduler.max_iters != saved["max_iterations"]:
            raise RuntimeError("The resumed learning-rate scheduler differs from the saved scheduler")
        if rates != saved["optimizer_lrs"]:
            raise RuntimeError("The resumed optimizer learning rates differ from the checkpoint")
        if len(self.optimizer.state) != saved["optimizer_states"]:
            raise RuntimeError("The resumed optimizer has missing parameter state")

        if comm.is_main_process():
            recipe.LOGGER.info(
                "Verified annealed LR at checkpoint %d. Optimizer group rates %s. Scheduler at %d of %d.",
                self.start_iter, sorted(set(rates)), self.scheduler.last_epoch, self.scheduler.max_iters,
            )


def worker(options):
    cfg = recipe.config_for_run(
        options.output, options.weights, backbone=options.backbone, gpu_count=options.num_gpus,
    )
    recipe.run_training(
        options, cfg, VerifiedSAM3Training, "DGFusion SAM 3 (corrected fusion)",
        preflight_steps=recipe.PREFLIGHT_STEPS,
    )


if __name__ == "__main__":
    recipe.main(worker, recipe.GPU_COUNT, __doc__, add_arguments=recipe.add_arguments)
