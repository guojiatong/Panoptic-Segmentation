"""Run the official four-sensor Swin-T recipe with a 100k iteration budget."""

import argparse
import json
import math
import os
from pathlib import Path

import torch

from train_ablation import CONFIG, SENSORS, train_net
from plateau_training import LOGGER, MusesTraining, TRAIN_SCENES
from detectron2.checkpoint import DetectionCheckpointer
from detectron2.data import DatasetCatalog, MetadataCatalog
from detectron2.engine import hooks
from detectron2.evaluation.evaluator import inference_context
from detectron2.evaluation.testing import flatten_results_dict
from detectron2.utils import comm
from detectron2.utils.events import CommonMetricPrinter, EventStorage


GPU_COUNT = 2
MAX_ITER = 100_000
GLOBAL_BATCH = 8
LOSS_INTERVAL = 1_000
VALIDATION_DATASET = "muses_panoptic_val"


def verify_splits(splits):
    train = DatasetCatalog.get("muses_panoptic_train")
    if len({sample["image_id"] for sample in train}) != len(train) or len(train) != TRAIN_SCENES:
        raise ValueError(f"Expected {TRAIN_SCENES:,} unique official MUSES training scenes")
    official_path = Path(MetadataCatalog.get(VALIDATION_DATASET).panoptic_json)
    official = json.loads(official_path.read_text())
    subsets = [json.loads((splits / f"{name}.json").read_text()) for name in ("dev100", "test150")]
    for section, id_field in (("images", "id"), ("annotations", "image_id")):
        dev, held = (subset[section] for subset in subsets)
        union = {row[id_field]: row for row in dev + held}
        canonical = {row[id_field]: row for row in official[section]}
        if (len(dev), len(held), len(union), len(official[section])) != (100, 150, 250, 250) or union != canonical:
            raise ValueError(f"The shared evaluation set differs from {official_path} ({section})")


def write_atomic(path, contents):
    staged = path.with_name(f".{path.name}.tmp")
    staged.write_text(contents)
    staged.replace(path)


class LossAndCheckpoint(hooks.HookBase):
    def __init__(self, output):
        self.output = output
        self.records = []
        self.best_pq = None
        self.best_iteration = None
        self.train_sum = 0.0

    def state_dict(self):
        return {"records": self.records, "best_pq": self.best_pq, "best_iteration": self.best_iteration}

    def load_state_dict(self, state):
        self.records = state["records"]
        self.best_pq = state["best_pq"]
        self.best_iteration = state["best_iteration"]

    def write_history(self):
        write_atomic(self.output / "metrics.json", "".join(json.dumps(row) + "\n" for row in self.records))

    def publish_best(self):
        latest = self.output / "model_last.pth"
        best = self.output / "model_best.pth"
        staged = self.output / ".model_best.link"
        staged.unlink(missing_ok=True)
        if not best.exists() or not best.samefile(latest):
            os.link(latest, staged)
            staged.replace(best)

    def restore_outputs(self, start_iter):
        if not self.records or self.records[-1]["iteration"] + 1 != start_iter:
            raise ValueError(f"Missing training history for resume iteration {start_iter}")
        if self.best_iteration == start_iter:
            self.publish_best()
        elif self.best_iteration is not None and not (self.output / "model_best.pth").is_file():
            raise FileNotFoundError("Missing model_best.pth for the resumed run")
        self.write_history()

    def after_step(self):
        trainer = self.trainer
        completed = trainer.iter + 1
        main = comm.is_main_process()
        if main:
            loss, _ = trainer.storage.latest()["total_loss"]
            self.train_sum += float(loss)
        if completed % LOSS_INTERVAL:
            return

        validation_loss = trainer.validation_loss()
        cfg = trainer.cfg
        results = trainer.test(cfg, trainer.model.module) if completed % cfg.TEST.EVAL_PERIOD == 0 else None
        if not main:
            return

        record = {
            "iteration": trainer.iter,
            "total_loss": self.train_sum / LOSS_INTERVAL,
            "validation_total_loss": validation_loss,
            "lr": max(group["lr"] for group in trainer.optimizer.param_groups),
        }
        self.train_sum = 0.0
        improved = False
        if results is not None:
            record.update({key: float(value) for key, value in flatten_results_dict(results).items()})
            pq = record["panoptic_seg/PQ"]
            if not math.isfinite(pq):
                raise RuntimeError(f"Nonfinite shared validation PQ at {completed}: {pq}")
            trainer._last_eval_results = results
            improved = self.best_pq is None or pq > self.best_pq
            if improved:
                self.best_pq = pq
                self.best_iteration = completed

        self.records.append(record)
        trainer.checkpointer.save("model_last", best_iteration=self.best_iteration, **record)
        if improved:
            self.publish_best()
        self.write_history()
        LOGGER.info(
            "Iteration %d mean train loss %.6f validation loss %.6f",
            completed, record["total_loss"], validation_loss,
        )


class SwinTraining(MusesTraining, train_net.Trainer):
    def build_hooks(self):
        replaced = (hooks.EvalHook, hooks.PeriodicCheckpointer, hooks.PeriodicWriter)
        result = [hook for hook in super().build_hooks() if not isinstance(hook, replaced)]
        self.loss_and_checkpoint = LossAndCheckpoint(Path(self.cfg.OUTPUT_DIR))
        result.append(self.loss_and_checkpoint)
        if comm.is_main_process():
            result.append(hooks.PeriodicWriter([CommonMetricPrinter(self.max_iter)], period=20))
        return result


def config_for_run(output, weights, film=False, ppm=False, ppm_level="res5",):

    args = train_net.default_argument_parser().parse_args([
        "--num-gpus", str(GPU_COUNT),
        "--config-file", CONFIG,
        "MODEL.WEIGHTS", str(weights),
        "OUTPUT_DIR", str(output),
        "SOLVER.MAX_ITER", str(MAX_ITER),
        "SOLVER.IMS_PER_BATCH", str(GLOBAL_BATCH),
        "MODEL.FILM.ENABLED", str(film),
        "MODEL.PPM.ENABLED", str(ppm),
        "MODEL.PPM.LEVEL", ppm_level,
    ])

    args.inference_only = False
    cfg = train_net.setup(args)

    if (
        tuple(cfg.DATASETS.TEST_PANOPTIC)
        != (VALIDATION_DATASET,)
        or cfg.TEST.EVAL_PERIOD != 10_000
    ):
        raise ValueError(
            "Expected the official MUSES validation dataset and PQ interval"
        )

    return cfg


def preflight(trainer):
    with EventStorage(0) as storage:
        for iteration in range(12):
            trainer.iter = iteration
            trainer.run_step()
            storage.step()
    if not trainer.optimizer.state:
        raise RuntimeError("No optimizer update completed during GPU preflight")

    model = trainer.model.module

    film_module = getattr(model, "film", None)
    if film_module is not None:

        for name, p in film_module.named_parameters():

            if not torch.isfinite(p).all().item():
                raise RuntimeError(f"Nonfinite parameter: {name}")

            if p not in trainer.optimizer.state:
                raise RuntimeError(f"No optimizer state: {name}")

        for level, modules in film_module.blocks.items():

            for modality, block in modules.items():

                changed = any(
                    p.detach().abs().max().item() > 0
                    for p in block.parameters()
                )

                if not changed:
                    raise RuntimeError(
                        f"FiLM did not update: {level}/{modality}"
                    )

        LOGGER.info("FiLM parameter update passed.")

    ppm_module = getattr(model, "ppm", None)

    if ppm_module is not None:

        for name, p in ppm_module.named_parameters():

            if not torch.isfinite(p).all().item():
                raise RuntimeError(
                    f"Nonfinite PPM parameter: {name}"
                )

            if p not in trainer.optimizer.state:
                raise RuntimeError(
                    f"No PPM optimizer state: {name}"
                )

        if ppm_module.project.weight.detach().abs().max().item() == 0:
            raise RuntimeError(
                "PPM projection did not update."
            )

        LOGGER.info("PPM parameter update passed.")

    with inference_context(model), torch.no_grad():
        batch = next(iter(trainer.build_test_loader(trainer.cfg, VALIDATION_DATASET)))
        model(batch)
    loss = trainer.validation_loss(limit=GPU_COUNT)
    torch.cuda.synchronize()
    device = torch.cuda.get_device_properties(torch.cuda.current_device())
    peaks = comm.all_gather((device.name, torch.cuda.max_memory_reserved() / 2**30))
    LOGGER.info(
        "GPU preflight passed with 12 train steps and full-resolution loss %.6f. Device peaks in GiB %s",
        loss, peaks,
    )


def worker(options):
    cfg = config_for_run(options.output, options.weights, film=options.film, ppm=options.ppm, ppm_level=options.ppm_level,)
    verify_splits(options.splits)
    trainer = SwinTraining(cfg)

    model = trainer.model.module
    film_module = getattr(model, "film", None)

    if (film_module is not None) != options.film:
        raise RuntimeError("Incorrect FiLM configuration.")

    if options.film:

        n = sum(
            p.numel()
            for p in film_module.parameters()
        )

        if n != 2306880:
            raise RuntimeError(f"Unexpected parameter count: {n}")

        optimizer_ids = {
            id(p)
            for group in trainer.optimizer.param_groups
            for p in group["params"]
        }

        for name, p in film_module.named_parameters():

            if not p.requires_grad or id(p) not in optimizer_ids:
                raise RuntimeError(f"Invalid optimizer parameter: {name}")

        LOGGER.info("FiLM trainable parameters: %d", n)


    ppm_module = getattr(model, "ppm", None)

    if (ppm_module is not None) != options.ppm:
        raise RuntimeError("Incorrect PPM configuration.")

    if options.ppm:

        if model.ppm_level != options.ppm_level:
            raise RuntimeError("Incorrect PPM level.")

        n = sum(
            p.numel()
            for p in ppm_module.parameters()
        )

        expected = {
            "res4": 443520,
            "res5": 1771776,
        }[options.ppm_level]

        if n != expected:
            raise RuntimeError(
                f"Unexpected PPM parameter count: {n}"
            )

        optimizer_ids = {
            id(p)
            for group in trainer.optimizer.param_groups
            for p in group["params"]
        }

        for name, p in ppm_module.named_parameters():

            if not p.requires_grad or id(p) not in optimizer_ids:
                raise RuntimeError(
                    f"Invalid PPM optimizer parameter: {name}"
                )

        LOGGER.info(
            "PPM level: %s, trainable parameters: %d",
            options.ppm_level,
            n,
        )

    trainer.resume_or_load(resume=options.resume)
    if set(trainer.model.module.modalities) != set(SENSORS):
        raise RuntimeError("Expected RGB, LiDAR, radar, and events")
    if options.preflight:
        preflight(trainer)
        return

    if options.resume and comm.is_main_process():
        trainer.loss_and_checkpoint.restore_outputs(trainer.start_iter)
    LOGGER.info("100k CAFuser starting at %d. Training set 1500, shared evaluation set 250, global batch 8", trainer.start_iter)
    if trainer.start_iter < trainer.max_iter:
        trainer.train()

    comm.synchronize()
    checkpoint = options.output / "model_best.pth"
    selected = DetectionCheckpointer(trainer.model).load(str(checkpoint), checkpointables=[])
    best_iteration = selected["iteration"] + 1
    del selected
    scores = trainer.test(cfg, trainer.model.module)
    loss = trainer.validation_loss()
    if comm.is_main_process():
        metrics = {key: float(value) for key, value in flatten_results_dict(scores).items()}
        result = {
            "checkpoint": checkpoint.name, "iteration": best_iteration, "scenes": 250,
            "validation_total_loss": loss, **metrics,
        }
        write_atomic(options.output / "best_evaluation.json", json.dumps(result, indent=2) + "\n")
        LOGGER.info(
            "Selected checkpoint iteration %d, PQ %.4f, shared validation loss %.6f",
            best_iteration, metrics["panoptic_seg/PQ"], loss,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--weights", required=True, type=Path)
    parser.add_argument("--splits", required=True, type=Path)
    parser.add_argument("--film", action="store_true", help="Enable multi-scale condition-guided FiLM.")
    parser.add_argument(
        "--ppm",
        action="store_true",
        help="Enable pyramid pooling.",
    )

    parser.add_argument(
        "--ppm-level",
        choices=["res4", "res5"],
        default="res5",
    )

    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--preflight", action="store_true")
    mode.add_argument("--resume", action="store_true")
    options = parser.parse_args()
    if not options.weights.is_file():
        parser.error(f"Missing official Swin-T initialization: {options.weights}")
    if torch.cuda.device_count() != GPU_COUNT:
        parser.error("Exactly four SCC GPUs are required")
    latest = options.output / "model_last.pth"
    if options.resume:
        if not latest.is_file():
            parser.error(f"No checkpoint at {latest}")
        marker = options.output / "last_checkpoint"
        if not marker.is_file() or marker.read_text().strip() != latest.name:
            write_atomic(marker, latest.name + "\n")
    elif latest.exists() or (options.output / "model_best.pth").exists():
        parser.error("Use --resume with an existing run")
    train_net.launch(worker, GPU_COUNT, dist_url="auto", args=(options,))
