"""Run the official four-sensor Swin-T recipe with a 100k iteration budget."""

import argparse
import errno
import json
import math
import os
from pathlib import Path
from shutil import copyfile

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


GPU_COUNT = 4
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
            try:
                os.link(latest, staged)
            except OSError as error:
                if error.errno not in (errno.EPERM, errno.EOPNOTSUPP, errno.EXDEV):
                    raise
                copyfile(latest, staged)
            staged.replace(best)

    def restore_outputs(self, start_iter, *, prior_best_host=None):
        if not self.records or self.records[-1]["iteration"] + 1 != start_iter:
            raise ValueError(f"Missing training history for resume iteration {start_iter}")
        if self.best_iteration == start_iter:
            self.publish_best()
        elif (
            self.best_iteration is not None
            and prior_best_host is None
            and not (self.output / "model_best.pth").is_file()
        ):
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


def config_for_run(output, weights, *, gpu_count=GPU_COUNT, overrides=()):
    args = train_net.default_argument_parser().parse_args([
        "--num-gpus", str(gpu_count), "--config-file", CONFIG,
        "MODEL.WEIGHTS", str(weights), "OUTPUT_DIR", str(output),
        "SOLVER.MAX_ITER", str(MAX_ITER), "SOLVER.IMS_PER_BATCH", str(GLOBAL_BATCH),
        *overrides,
    ])
    args.inference_only = False
    cfg = train_net.setup(args)
    if tuple(cfg.DATASETS.TEST_PANOPTIC) != (VALIDATION_DATASET,) or cfg.TEST.EVAL_PERIOD != 10_000:
        raise ValueError("Expected the official MUSES validation dataset and PQ interval")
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
    with inference_context(model), torch.no_grad():
        batch = next(iter(trainer.build_test_loader(trainer.cfg, VALIDATION_DATASET)))
        model(batch)
    loss = trainer.validation_loss(limit=comm.get_world_size())
    torch.cuda.synchronize()
    device = torch.cuda.get_device_properties(torch.cuda.current_device())
    peaks = comm.all_gather((device.name, torch.cuda.max_memory_reserved() / 2**30))
    LOGGER.info(
        "GPU preflight passed with 12 train steps and full-resolution loss %.6f. Device peaks in GiB %s",
        loss, peaks,
    )


def run_training(options, cfg, trainer_type, name, *, prior_best_host=None):
    verify_splits(options.splits)
    trainer = trainer_type(cfg)
    trainer.resume_or_load(resume=options.resume)
    if set(trainer.model.module.modalities) != set(SENSORS):
        raise RuntimeError("Expected RGB, LiDAR, radar, and events")
    if options.preflight:
        preflight(trainer)
        return

    if options.resume and comm.is_main_process():
        trainer.loss_and_checkpoint.restore_outputs(trainer.start_iter, prior_best_host=prior_best_host)
    LOGGER.info(
        "100k %s starting at %d. Training set 1500, shared evaluation set 250, global batch 8",
        name, trainer.start_iter,
    )
    if trainer.start_iter < trainer.max_iter:
        trainer.train()

    comm.synchronize()
    checkpoint = options.output / "model_best.pth"
    if prior_best_host and not checkpoint.is_file():
        if comm.is_main_process():
            hook = trainer.loss_and_checkpoint
            best_iteration = hook.best_iteration
            if best_iteration is None or best_iteration > trainer.start_iter:
                raise FileNotFoundError(f"Missing best checkpoint from iteration {best_iteration}")
            record = next(row for row in hook.records if row["iteration"] + 1 == best_iteration)
            result = {
                "checkpoint": checkpoint.name, "checkpoint_host": prior_best_host,
                "iteration": best_iteration, "scenes": 250,
                "validation_total_loss": record["validation_total_loss"],
                **{key: value for key, value in record.items() if "/" in key},
            }
            write_atomic(options.output / "best_evaluation.json", json.dumps(result, indent=2) + "\n")
            LOGGER.info(
                "Selected checkpoint iteration %d, PQ %.4f, retained on %s",
                best_iteration, result["panoptic_seg/PQ"], prior_best_host,
            )
        return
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


def worker(options):
    cfg = config_for_run(options.output, options.weights)
    run_training(options, cfg, SwinTraining, "CAFuser")


def main(run_worker=worker, gpu_count=GPU_COUNT, description=__doc__):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--weights", required=True, type=Path)
    parser.add_argument("--splits", required=True, type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--preflight", action="store_true")
    mode.add_argument("--resume", action="store_true")
    options = parser.parse_args()
    if not options.weights.is_file():
        parser.error(f"Missing backbone initialization: {options.weights}")
    if torch.cuda.device_count() != gpu_count:
        parser.error(f"Expected exactly {gpu_count} visible SCC GPUs")
    latest = options.output / "model_last.pth"
    if options.resume:
        if not latest.is_file():
            parser.error(f"No checkpoint at {latest}")
        marker = options.output / "last_checkpoint"
        if not marker.is_file() or marker.read_text().strip() != latest.name:
            write_atomic(marker, latest.name + "\n")
    elif latest.exists() or (options.output / "model_best.pth").exists():
        parser.error("Use --resume with an existing run")
    train_net.launch(run_worker, gpu_count, dist_url="auto", args=(options,))


if __name__ == "__main__":
    main()
