"""Continue the completed 20k source experiment to 100k in an isolated branch."""
import argparse
import copy
from datetime import timedelta
import json
import os
from pathlib import Path
import socket
import sys
import time

EXTENSION = Path(__file__).resolve().parent
ORIGIN = EXTENSION.parents[1]
os.environ["JOINT_WORK"] = str(ORIGIN)
sys.path.insert(0, str(ORIGIN))

import pretrain_joint as source
from joint_data import JointDataset
from joint_model import DOMAINS, JointSemanticModel, build_backbone, build_optimizer
from continuation_schedule import RestartedPolynomialSchedule
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn import functional as F
from torch.nn.parallel import DistributedDataParallel


def read_plan():
    return json.loads((EXTENSION / "manifests/continuation_plan.json").read_text())


def verify_protected(plan):
    for path, digest in plan["protected_files"].items():
        if source.sha256(path) != digest:
            raise RuntimeError(f"Original experiment input changed: {path}")


def configuration(plan, mode):
    config = copy.deepcopy(plan["source_config"])
    config.update(mode=mode, max_iter=100000, warmup=500)
    config["continuation"] = {
        "parent_checkpoint": plan["parent_checkpoint"],
        "parent_sha256": plan["parent_sha256"],
        "parent_completed_iterations": 20000,
        "additional_iterations": 80000,
        "schedule": "100k-total polynomial envelope with 500-step restart warmup",
        "warmup_start_factor": 0.01,
        "not_equivalent_to_uninterrupted_100k": True,
    }
    config["continuation_inputs"] = {
        str(path): source.sha256(path) for path in
        (Path(__file__), EXTENSION / "continuation_schedule.py",
         EXTENSION / "manifests/continuation_plan.json")
    }
    return config


def restore_training(previous, resumed, device):
    model = JointSemanticModel()
    model.load_state_dict(previous["model"], strict=True)
    model.to(device)
    optimizer = build_optimizer(model)
    optimizer.load_state_dict(previous["optimizer"])
    # The old optimizer's current learning rates are zero. Use its saved bases.
    schedule = RestartedPolynomialSchedule(optimizer, previous["scheduler"]["base_lrs"])
    if resumed:
        schedule.load_state_dict(previous["scheduler"])
    else:
        assert previous["completed_iterations"] == 20000
        assert previous["scheduler"]["max_iter"] == 20000
        assert previous["scheduler"]["completed"] == 20000
        assert all(group["lr"] == 0 for group in previous["optimizer"]["param_groups"])
    assert schedule.completed == previous["completed_iterations"]
    if schedule.completed < 100000:
        assert min(group["lr"] for group in optimizer.param_groups) > 0
    return model, optimizer, schedule


def cpu_check(plan):
    verify_protected(plan)
    previous = torch.load(plan["parent_checkpoint"], map_location="cpu", weights_only=True)
    source.assert_equal(previous["config"], plan["source_config"], "parent config")
    assert len(previous["rank_states"]) == 2
    assert previous["completed_iterations"] == 20000
    assert previous["optimizer_updates"] + previous["amp_skips"] == 20000
    model, optimizer, schedule = restore_training(previous, False, "cpu")
    source.assert_equal(model.state_dict(), previous["model"], "restored full model")
    actual = optimizer.state_dict()
    source.assert_equal(actual["state"], previous["optimizer"]["state"], "AdamW moments")
    for old, restored in zip(previous["optimizer"]["param_groups"], actual["param_groups"]):
        source.assert_equal({k: v for k, v in old.items() if k != "lr"},
                            {k: v for k, v in restored.items() if k != "lr"},
                            "optimizer settings except intentional LR restart")
    for value in model.state_dict().values():
        if value.is_floating_point():
            assert torch.isfinite(value).all()
    result = {"passed": True, "parent_completed_iterations": 20000,
              "target_total_iterations": 100000, "additional_iterations": 80000,
              "full_model_loading": "PASS", "optimizer_moments_restored": "PASS",
              "optimizer_groups": len(optimizer.param_groups),
              "initial_continuation_lrs": sorted(set(g["lr"] for g in optimizer.param_groups)),
              "scheduler": schedule.state_dict(), "protected_files": "UNCHANGED"}
    source.atomic_json(EXTENSION / "manifests/cpu_check.json", result)
    print(json.dumps({k: v for k, v in result.items() if k != "scheduler"}, indent=2), flush=True)


def export_backbone(model, completed, config, output, plan):
    if completed != 100000 or config["max_iter"] != 100000:
        raise RuntimeError("Export requires all 100,000 total source iterations")
    state = {k: v.detach().cpu().clone() for k, v in model.backbone.state_dict().items()}
    target = build_backbone()
    expected = target.state_dict()
    assert set(state) == set(expected) and len(state) == 189
    for key, value in state.items():
        assert value.shape == expected[key].shape and value.dtype == expected[key].dtype
        if value.is_floating_point():
            assert torch.isfinite(value).all()
    for key, value in target.named_buffers():
        assert torch.equal(value, state[key]), key
    target.load_state_dict(state, strict=True)
    destination = EXTENSION / "checkpoints/joint_backbone_100k.pth"
    source.atomic_save(destination, {"model": {"backbone." + k: v for k, v in state.items()}})
    verify_protected(plan)
    audit = {"completed_iterations": completed, "additional_iterations": 80000,
             "parent_checkpoint_sha256": plan["parent_sha256"],
             "parent_backbone_sha256": plan["parent_backbone_sha256"],
             "backbone_entries": 189, "only_backbone": True, "strict_loading": "PASS",
             "sha256": source.sha256(destination), "backbone_path": str(destination),
             "source_run": str(output), "datasets": list(DOMAINS), "global_batch": 8,
             "initialization_sha256": config["initialization_sha256"],
             "continuation": config["continuation"],
             "selection": "final fixed-budget checkpoint; no validation selection",
             "original_experiment_files": "UNCHANGED"}
    source.atomic_json(EXTENSION / "manifests/joint_backbone_transfer_100k.json", audit)
    source.atomic_json(output / "completion.json", audit)
    print("SOURCE CONTINUATION: PASS; 100000 total iterations; separate backbone exported", flush=True)


def worker(rank, world, options, port, plan):
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", init_method=f"tcp://127.0.0.1:{port}",
                            world_size=world, rank=rank, timeout=timedelta(minutes=30))
    loaders = {}
    try:
        config = configuration(plan, options.mode)
        previous_path = options.output / "model_last.pth" if options.resume else Path(plan["parent_checkpoint"])
        previous = torch.load(previous_path, map_location="cpu", weights_only=True)
        expected_config = config if options.resume else plan["source_config"]
        source.assert_equal(previous["config"], expected_config, "checkpoint config")
        assert config["world_size"] == world == len(previous["rank_states"]) == 2
        if rank == 0 and not options.resume:
            source.atomic_json(options.output / "config.json", config)
        source.set_seed(config["seed"])
        stats, _ = source.load_stats()
        train_data, val_data = {}, {}
        for domain in DOMAINS:
            train, _ = source.read_records(domain, "train")
            val, _ = source.read_records(domain, "val")
            kwargs = {"lidar_mean": stats["mean"], "lidar_std": stats["std"]} if domain == "kitti" else {}
            train_data[domain] = JointDataset(train, domain, train=True, **kwargs)
            val_data[domain] = JointDataset(val, domain, train=False, **kwargs)
        model, optimizer, schedule = restore_training(previous, options.resume, rank)
        scaler = torch.cuda.amp.GradScaler()
        scaler.load_state_dict(previous["grad_scaler"])
        source.assert_equal(scaler.state_dict(), previous["grad_scaler"], "AMP state")
        completed = previous["completed_iterations"]
        updates, skips = previous["optimizer_updates"], previous["amp_skips"]
        ddp = DistributedDataParallel(model, device_ids=[rank], broadcast_buffers=False, find_unused_parameters=True)
        source.set_seed(config["seed"] + rank)
        for domain in DOMAINS:
            saved = previous["rank_states"][rank]["loaders"][domain]
            loaders[domain] = source.CyclingLoader(train_data[domain], domain, rank, world,
                                                 config["workers_per_rank"], config["seed"], saved)
            source.assert_equal(loaders[domain].state_dict(), saved, f"restored {domain} loader")
        source.restore_rng(previous["rank_states"][rank]["rng"])
        source.assert_equal(source.capture_rng(), previous["rank_states"][rank]["rng"], "restored RNG")
        del previous
        started_at, updates_at_start = completed, updates
        if options.mode == "smoke":
            assert completed == (20020 if options.resume else 20000)
            end = 20024 if options.resume else 20020
        else:
            assert 20000 <= completed <= 100000
            end = 100000
        probe = next(model.backbone.parameters())
        before_probe = probe.detach().clone() if options.mode == "smoke" else None
        updated_domains = set()
        if rank == 0:
            print(f"Restored full training state at {completed}; target={end}; "
                  f"next LR={max(g['lr'] for g in optimizer.param_groups):.8g}", flush=True)
        interval_start, interval_loss, interval_count = time.monotonic(), 0.0, 0
        for step in range(completed, end):
            domain = DOMAINS[step % len(DOMAINS)]
            batch = loaders[domain].next()
            rgb, lidar, labels = (batch[key].to(rank) for key in ("rgb", "lidar", "label"))
            valid = (labels != 255).sum().to(dtype=torch.float64)
            dist.all_reduce(valid)
            if valid <= 0:
                raise RuntimeError("Global batch has no valid semantic pixels")
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16):
                logits = ddp(rgb, lidar, domain)
                loss_sum = F.cross_entropy(logits, labels, ignore_index=255, reduction="sum")
                loss = loss_sum * world / valid.float()
            if not torch.isfinite(loss):
                raise RuntimeError(f"Nonfinite source loss at iteration {step}")
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            active = [p for p in model.parameters() if p.grad is not None]
            torch.nn.utils.clip_grad_norm_(active, 0.01)
            before_scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            skipped = scaler.get_scale() < before_scale
            skips += int(skipped)
            updates += int(not skipped)
            if not skipped:
                updated_domains.add(domain)
            completed = step + 1
            schedule.step(completed)
            global_loss = loss_sum.detach().double()
            dist.all_reduce(global_loss)
            scalar_loss = float(global_loss / valid)
            torch.cuda.synchronize()
            interval_loss += scalar_loss
            interval_count += 1
            if rank == 0 and (completed % 20 == 0 or completed == end):
                record = {"completed_iterations": completed, "dataset": domain,
                          "additional_completed_iterations": completed - 20000,
                          "mean_cross_entropy": interval_loss / interval_count,
                          "seconds_per_iteration": (time.monotonic() - interval_start) / interval_count,
                          "optimizer_updates": updates, "amp_skips": skips,
                          "lr": max(g["lr"] for g in optimizer.param_groups),
                          "peak_gpu_gib": torch.cuda.max_memory_reserved() / 2 ** 30}
                with (options.output / "metrics.jsonl").open("a") as stream:
                    stream.write(json.dumps(record, allow_nan=False) + "\n")
                print(json.dumps(record, allow_nan=False), flush=True)
                interval_start, interval_loss, interval_count = time.monotonic(), 0.0, 0
            if options.mode == "train" and (completed % 5000 == 0 or completed == end):
                result = source.validate(model, val_data, rank, world, config["val_limit"], config["seed"])
                if rank == 0:
                    source.atomic_json(options.output / f"validation_{completed:06d}.json", result)
                    print(f"VALIDATION {completed}: {json.dumps(result)}", flush=True)
            if options.mode == "train" and (completed % 1000 == 0 or completed == end):
                source.checkpoint(options.output / "model_last.pth", model, optimizer, schedule, scaler,
                                  completed, loaders, config, updates, skips)
                if rank == 0:
                    print(f"CHECKPOINT: {completed} iterations", flush=True)
        if options.mode == "smoke":
            assert updates > updates_at_start and updated_domains == set(DOMAINS)
            assert not torch.equal(before_probe, probe), "Backbone did not change after LR restart"
            result = source.validate(model, val_data, rank, world, 2, config["seed"])
            path = options.output / "model_last.pth"
            source.checkpoint(path, model, optimizer, schedule, scaler, completed, loaders, config, updates, skips)
            saved = torch.load(path, map_location="cpu", weights_only=True)
            source.assert_equal(model.state_dict(), saved["model"], "model serialization")
            source.assert_equal(optimizer.state_dict(), saved["optimizer"], "optimizer serialization")
            source.assert_equal(schedule.state_dict(), saved["scheduler"], "schedule serialization")
            source.assert_equal(scaler.state_dict(), saved["grad_scaler"], "AMP serialization")
            if rank == 0:
                result_name = "smoke_resume_result.json" if options.resume else "smoke_result.json"
                source.atomic_json(options.output / result_name, {
                    "passed": True, "started_at_iteration": started_at, "completed_iterations": completed,
                    "fresh_process_resume": options.resume, "optimizer_updates": updates,
                    "amp_skips": skips, "backbone_changed": True, "updated_domains": sorted(updated_domains),
                    "positive_learning_rate": min(g["lr"] for g in optimizer.param_groups) > 0,
                    "checkpoint_roundtrip": "PASS", "validation": result})
                print("CONTINUATION SMOKE RESUME: PASS" if options.resume else "CONTINUATION SMOKE: PASS", flush=True)
        elif rank == 0:
            export_backbone(model, completed, config, options.output, plan)
        dist.barrier()
    finally:
        original_error = sys.exc_info()[0] is not None
        cleanup_error = None
        for loader in loaders.values():
            try:
                loader.close()
            except Exception as error:
                print(f"Loader cleanup failed: {error}", file=sys.stderr, flush=True)
                cleanup_error = error
        if dist.is_initialized():
            dist.destroy_process_group()
        if cleanup_error is not None and not original_error:
            raise cleanup_error


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("smoke", "train"), default="train")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--check-only", action="store_true")
    options = parser.parse_args()
    plan = read_plan()
    verify_protected(plan)
    if options.check_only:
        cpu_check(plan)
        return
    if torch.cuda.device_count() != 2:
        parser.error("Exactly two allocated GPUs are required to preserve saved rank states")
    if options.output is None:
        parser.error("--output is required")
    options.output = options.output.resolve()
    if not options.output.is_relative_to(EXTENSION / "runs"):
        parser.error("Output must be inside this continuation's separate runs directory")
    if options.resume:
        if not (options.output / "model_last.pth").is_file():
            parser.error("Continuation resume requires a saved checkpoint in its own output")
    elif options.output.exists() and any(options.output.iterdir()):
        parser.error("A new continuation invocation requires an empty output directory")
    options.output.mkdir(parents=True, exist_ok=True)
    with socket.socket() as handle:
        handle.bind(("127.0.0.1", 0))
        port = handle.getsockname()[1]
    mp.spawn(worker, args=(2, options, port, plan), nprocs=2, join=True)


if __name__ == "__main__":
    main()
