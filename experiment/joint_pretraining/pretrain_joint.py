"""Joint DELIVER/KITTI RGB-LiDAR semantic pretraining of CAFuser's exact backbone."""
import argparse
from datetime import timedelta
import hashlib
import json
import math
import os
from pathlib import Path
import random
import socket
import sys
import time

import transfer_runtime  # Install filesystem-free multiprocessing sockets in all spawn children.
import numpy as np
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn import functional as F
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, DistributedSampler, Subset

from joint_model import (WORK, REPO, DOMAINS, CLASSES, JointSemanticModel, PolynomialSchedule,
                         build_backbone, build_optimizer, initialize_imagenet)


def sha256(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def atomic_json(path, data):
    staged = path.with_name(path.name + ".tmp")
    staged.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    staged.replace(path)


def atomic_save(path, data):
    staged = path.with_name(path.name + ".tmp")
    torch.save(data, staged)
    staged.replace(path)


def seed_worker(worker_id):
    seed = torch.initial_seed() % (2 ** 32)
    random.seed(seed)
    np.random.seed(seed)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)


def read_records(domain, split):
    path = WORK / "manifests" / f"{domain}_{split}.json"
    if path.is_file():
        value = json.loads(path.read_text())
    else:
        path = WORK / "manifests" / f"{domain}.json"
        value = json.loads(path.read_text())[split]
    if not isinstance(value, list) or not value:
        raise ValueError(f"Empty or invalid records: {path}")
    return value, path


def load_stats():
    path = WORK / "manifests/kitti_stats.json"
    value = json.loads(path.read_text())["kitti"]
    mean, std = value["mean"], value["std"]
    assert len(mean) == len(std) == 3 and all(math.isfinite(v) for v in mean + std)
    assert all(v > 0 for v in std)
    return value, path


class CyclingLoader:
    def __init__(self, dataset, domain, rank, world, workers, seed, state=None):
        self.dataset, self.domain = dataset, domain
        self.rank, self.world, self.workers, self.seed = rank, world, workers, seed
        self.epoch = state["epoch"] if state else 0
        self.consumed = 0
        self.managed = None
        self.iterator = None
        self._open()
        if state:
            for _ in range(state["consumed"]):
                self.next()

    def _open(self):
        sampler = DistributedSampler(self.dataset, num_replicas=self.world,
            rank=self.rank, shuffle=True, seed=self.seed + 100 * DOMAINS.index(self.domain), drop_last=False)
        sampler.set_epoch(self.epoch)
        generator = torch.Generator().manual_seed(self.seed + 100000 * DOMAINS.index(self.domain)
                                                  + self.epoch * self.world + self.rank)
        loader = DataLoader(self.dataset, batch_size=8 // self.world, sampler=sampler,
            drop_last=True, num_workers=self.workers, worker_init_fn=seed_worker,
            generator=generator, pin_memory=False)
        if len(loader) == 0:
            raise ValueError(f"Too few {self.domain} training records for global batch 8")
        self.managed = transfer_runtime.ManagedLoader(loader)
        self.iterator = iter(self.managed)

    def next(self):
        try:
            batch = next(self.iterator)
        except StopIteration:
            self.managed.close()
            self.epoch += 1
            self.consumed = 0
            self._open()
            batch = next(self.iterator)
        self.consumed += 1
        return batch

    def state_dict(self):
        return {"epoch": self.epoch, "consumed": self.consumed}

    def close(self):
        if self.managed is not None:
            self.managed.close()


def capture_rng():
    numpy_state = np.random.get_state()
    return {"python": random.getstate(),
            "numpy": (numpy_state[0], numpy_state[1].tolist(), *numpy_state[2:]),
            "torch": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state()}


def restore_rng(state):
    random.setstate(state["python"])
    ns = state["numpy"]
    np.random.set_state((ns[0], np.asarray(ns[1], dtype=np.uint32), *ns[2:]))
    torch.set_rng_state(state["torch"])
    torch.cuda.set_rng_state(state["cuda"])


def checkpoint(path, model, optimizer, schedule, scaler, completed, loaders, config, updates, skips):
    local = {"rng": capture_rng(), "loaders": {key: loader.state_dict() for key, loader in loaders.items()}}
    ranks = [None] * dist.get_world_size()
    dist.all_gather_object(ranks, local)
    if dist.get_rank() == 0:
        atomic_save(path, {"model": model.state_dict(), "optimizer": optimizer.state_dict(),
            "scheduler": schedule.state_dict(), "grad_scaler": scaler.state_dict(),
            "completed_iterations": completed, "rank_states": ranks, "config": config,
            "optimizer_updates": updates, "amp_skips": skips})
    dist.barrier()


def assert_equal(actual, expected, name="state"):
    if torch.is_tensor(expected):
        assert torch.equal(actual.detach().cpu(), expected.cpu()), name
    elif isinstance(expected, dict):
        assert set(actual) == set(expected), name
        for key in expected:
            assert_equal(actual[key], expected[key], f"{name}.{key}")
    elif isinstance(expected, (list, tuple)):
        assert len(actual) == len(expected), name
        for i, (a, b) in enumerate(zip(actual, expected)):
            assert_equal(a, b, f"{name}[{i}]")
    else:
        assert actual == expected, name


def validate(model, datasets, rank, world, limit, seed):
    was_training = model.training
    model.eval()
    results = {}
    with torch.inference_mode():
        for domain in DOMAINS:
            indices = list(range(len(datasets[domain])))
            if limit and len(indices) > limit:
                indices = sorted(random.Random(seed + 997 * DOMAINS.index(domain)).sample(indices, limit))
            count = CLASSES[domain]
            confusion = torch.zeros((count, count), dtype=torch.int64, device=rank)
            totals = torch.zeros(3, dtype=torch.float64, device=rank)
            loader = DataLoader(Subset(datasets[domain], indices[rank::world]), batch_size=1, num_workers=0)
            for batch in loader:
                rgb, lidar, labels = (batch[key].to(rank) for key in ("rgb", "lidar", "label"))
                with torch.autocast("cuda", dtype=torch.float16):
                    logits = model(rgb, lidar, domain)
                    loss = F.cross_entropy(logits, labels, ignore_index=255, reduction="sum")
                valid = labels != 255
                prediction = logits.argmax(1)
                confusion += torch.bincount((labels[valid] * count + prediction[valid]).flatten(),
                                             minlength=count * count).reshape(count, count)
                totals += torch.stack((loss.double(), valid.sum().double(), loss.new_tensor(1).double()))
            dist.all_reduce(confusion)
            dist.all_reduce(totals)
            assert int(totals[2]) == len(indices) and totals[1] > 0
            intersection = confusion.diag().double()
            union = confusion.sum(0) + confusion.sum(1) - intersection
            present = union > 0
            value = float((intersection[present] / union[present]).mean() * 100)
            loss = float(totals[0] / totals[1])
            if not math.isfinite(value) or not math.isfinite(loss):
                raise RuntimeError(f"Nonfinite {domain} validation")
            results[domain] = {"mIoU": value, "cross_entropy": loss,
                               "scenes": int(totals[2]), "classes_present": int(present.sum())}
    model.train(was_training)
    return results


def export_backbone(model, completed, config, output):
    if completed != config["max_iter"] or completed != 20000:
        raise RuntimeError("The transfer artifact requires all 20,000 source iterations")
    source = {key: value.detach().cpu().clone() for key, value in model.backbone.state_dict().items()}
    target = build_backbone()
    expected = target.state_dict()
    assert set(source) == set(expected) and len(source) == 189
    for key, value in source.items():
        assert value.shape == expected[key].shape and value.dtype == expected[key].dtype, key
        if value.is_floating_point():
            assert torch.isfinite(value).all(), key
    for key, value in target.named_buffers():
        assert torch.equal(value, source[key]), key
    target.load_state_dict(source, strict=True)
    destination = WORK / "checkpoints/joint_backbone_only.pth"
    atomic_save(destination, {"model": {"backbone." + key: value for key, value in source.items()}})
    audit = {"completed_iterations": completed, "backbone_entries": len(source),
             "sha256": sha256(destination), "backbone_sha256": sha256(destination),
             "initialization_sha256": config["initialization_sha256"],
             "source_initialization": "official ImageNet-22K Swin-T; baseline conversion/matching",
             "datasets": list(DOMAINS), "global_batch": 8, "only_backbone": True,
             "strict_loading": "PASS", "source_run": str(output),
             "selection": "final fixed-budget iteration; no source validation selection"}
    atomic_json(WORK / "manifests/joint_backbone_transfer.json", audit)
    return audit


def worker(rank, world, options, port):
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", init_method=f"tcp://127.0.0.1:{port}",
                            world_size=world, rank=rank, timeout=timedelta(minutes=30))
    set_seed(options.seed)
    loaders = {}
    try:
        from joint_data import JointDataset
        stats, stats_path = load_stats()
        train_data, val_data, manifest_paths = {}, {}, []
        for domain in DOMAINS:
            train, train_path = read_records(domain, "train")
            val, val_path = read_records(domain, "val")
            manifest_paths.extend((train_path, val_path))
            kwargs = {"lidar_mean": stats["mean"], "lidar_std": stats["std"]} if domain == "kitti" else {}
            train_data[domain] = JointDataset(train, domain, train=True, **kwargs)
            val_data[domain] = JointDataset(val, domain, train=False, **kwargs)
        config = {"mode": options.mode, "max_iter": options.max_iter, "global_batch": 8,
            "world_size": world, "seed": options.seed, "workers_per_rank": options.workers,
            "crop": [512, 1024], "base_lr": 1e-4, "backbone_multiplier": 0.1,
            "weight_decay": 0.05, "poly_power": 0.9, "warmup": 0, "clip_norm": 0.01,
            "val_limit": options.val_limit,
            "architecture": "CAFuser D2SwinTransformer + disposable two-stream FPN and dataset heads",
            "initialization_sha256": sha256(options.weights),
            "input_files": {str(path): sha256(path) for path in sorted(set(manifest_paths + [stats_path,
                WORK / "joint_model.py", WORK / "pretrain_joint.py", WORK / "joint_data.py", WORK / "transfer_runtime.py",
                REPO / "OneFormer/oneformer/modeling/backbone/swin.py",
                WORK / "reference/configs/cafuser_swin_four_100k.resolved.yaml"]))},
            "scenes": {domain: {"train": len(train_data[domain]), "val": len(val_data[domain])} for domain in DOMAINS}}
        previous = None
        if options.resume:
            previous = torch.load(options.output / "model_last.pth", map_location="cpu", weights_only=True)
            assert_equal(previous["config"], config, "resume config")
        elif rank == 0:
            atomic_json(options.output / "config.json", config)

        model = JointSemanticModel()
        if previous is None:
            audit = initialize_imagenet(model, options.weights)
            if rank == 0:
                atomic_json(options.output / "initialization_audit.json", audit)
        else:
            model.load_state_dict(previous["model"], strict=True)
        model.to(rank)
        optimizer = build_optimizer(model)
        schedule = PolynomialSchedule(optimizer, options.max_iter)
        scaler = torch.cuda.amp.GradScaler()
        completed, updates, skips = 0, 0, 0
        if previous is not None:
            optimizer.load_state_dict(previous["optimizer"])
            schedule.load_state_dict(previous["scheduler"])
            scaler.load_state_dict(previous["grad_scaler"])
            completed = previous["completed_iterations"]
            updates, skips = previous["optimizer_updates"], previous["amp_skips"]
        ddp = DistributedDataParallel(model, device_ids=[rank], broadcast_buffers=False, find_unused_parameters=True)
        set_seed(options.seed + rank)
        for domain in DOMAINS:
            state = previous["rank_states"][rank]["loaders"][domain] if previous else None
            loaders[domain] = CyclingLoader(train_data[domain], domain, rank, world, options.workers, options.seed, state)
        if previous is not None:
            for domain in DOMAINS:
                assert_equal(loaders[domain].state_dict(), previous["rank_states"][rank]["loaders"][domain],
                             f"restored {domain} loader")
            restore_rng(previous["rank_states"][rank]["rng"])
            assert_equal(capture_rng(), previous["rank_states"][rank]["rng"], "restored RNG")
            del previous

        started_at, updates_at_start = completed, updates
        if options.mode == "smoke" and options.resume and completed != 16:
            raise RuntimeError("Fresh-process smoke resume requires the completed 16-step smoke checkpoint")
        end = (20 if options.resume else 16) if options.mode == "smoke" else options.max_iter
        interval_start, interval_loss, interval_count = time.monotonic(), 0.0, 0
        durations = []
        for step in range(completed, end):
            domain = DOMAINS[step % len(DOMAINS)]
            started = time.monotonic()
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
            active = [parameter for parameter in model.parameters() if parameter.grad is not None]
            torch.nn.utils.clip_grad_norm_(active, 0.01)
            before = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            skipped = scaler.get_scale() < before
            skips += int(skipped)
            updates += int(not skipped)
            completed = step + 1
            schedule.step(completed)
            global_loss = loss_sum.detach().double()
            dist.all_reduce(global_loss)
            scalar_loss = float(global_loss / valid)
            torch.cuda.synchronize()
            elapsed = time.monotonic() - started
            if step >= 4:
                durations.append(elapsed)
            interval_loss += scalar_loss
            interval_count += 1
            if rank == 0 and (completed % 20 == 0 or completed == end):
                record = {"completed_iterations": completed, "dataset": domain,
                    "mean_cross_entropy": interval_loss / interval_count,
                    "seconds_per_iteration": (time.monotonic() - interval_start) / interval_count,
                    "optimizer_updates": updates, "amp_skips": skips,
                    "lr": max(group["lr"] for group in optimizer.param_groups),
                    "peak_gpu_gib": torch.cuda.max_memory_reserved() / 2 ** 30}
                with (options.output / "metrics.jsonl").open("a") as stream:
                    stream.write(json.dumps(record, allow_nan=False) + "\n")
                print(json.dumps(record, allow_nan=False), flush=True)
                interval_start, interval_loss, interval_count = time.monotonic(), 0.0, 0

            if options.mode == "train" and (completed % 5000 == 0 or completed == end):
                result = validate(model, val_data, rank, world, options.val_limit, options.seed)
                if rank == 0:
                    atomic_json(options.output / f"validation_{completed:06d}.json", result)
                    print(f"VALIDATION {completed}: {json.dumps(result)}", flush=True)
            if options.mode == "train" and (completed % 1000 == 0 or completed == end):
                checkpoint(options.output / "model_last.pth", model, optimizer, schedule, scaler,
                           completed, loaders, config, updates, skips)
                if rank == 0:
                    print(f"CHECKPOINT: {completed} iterations", flush=True)

        if not optimizer.state or updates == 0:
            raise RuntimeError("No optimizer update completed")
        for domain in DOMAINS:
            if not any(parameter in optimizer.state for parameter in model.heads[domain].parameters()):
                raise RuntimeError(f"No optimizer update for {domain} head")
        if options.mode == "smoke":
            if updates <= updates_at_start:
                raise RuntimeError("Smoke invocation did not complete an optimizer update")
            result = validate(model, val_data, rank, world, 2, options.seed)
            path = options.output / "model_last.pth"
            checkpoint(path, model, optimizer, schedule, scaler, completed, loaders, config, updates, skips)
            saved = torch.load(path, map_location="cpu", weights_only=True)
            first = next(model.parameters())
            with torch.no_grad():
                first.flatten()[0].add_(1)
            model.load_state_dict(saved["model"], strict=True)
            optimizer.load_state_dict(saved["optimizer"])
            schedule.load_state_dict(saved["scheduler"])
            scaler.load_state_dict(saved["grad_scaler"])
            assert_equal(model.state_dict(), saved["model"], "model")
            assert_equal(optimizer.state_dict(), saved["optimizer"], "optimizer")
            assert_equal(schedule.state_dict(), saved["scheduler"], "scheduler")
            assert_equal(scaler.state_dict(), saved["grad_scaler"], "AMP")
            del saved
            peaks = [None] * world
            dist.all_gather_object(peaks, {"gpu": torch.cuda.get_device_name(rank),
                "peak_gib": torch.cuda.max_memory_reserved() / 2 ** 30,
                "seconds_per_iteration": sum(durations) / max(1, len(durations))})
            if rank == 0:
                result_name = "smoke_resume_result.json" if options.resume else "smoke_result.json"
                atomic_json(options.output / result_name, {"passed": True,
                    "global_batch": 8, "gpus": world, "steps": completed,
                    "started_at_iteration": started_at, "fresh_process_resume": options.resume,
                    "optimizer_updates": updates, "amp_skips": skips,
                    "devices": peaks, "validation": result, "checkpoint_roundtrip": "PASS",
                    "note": "No final transfer artifact is exported from smoke checks."})
                print("JOINT SOURCE SMOKE RESUME: PASS" if options.resume else "JOINT SOURCE SMOKE: PASS", flush=True)
        elif rank == 0:
            audit = export_backbone(model, completed, config, options.output)
            atomic_json(options.output / "completion.json", audit)
            print(f"JOINT SOURCE TRAINING: PASS; {completed} iterations; backbone exported", flush=True)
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
    parser.add_argument("--mode", choices=("smoke", "train"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--max-iter", type=int, default=20000)
    parser.add_argument("--num-gpus", type=int)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--val-limit", type=int, default=250, help="Deterministic source validation images per dataset; 0 means all")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--weights", type=Path, default=WORK / "checkpoints/swin_tiny_patch4_window7_224_22k.pkl")
    options = parser.parse_args()
    world = options.num_gpus or torch.cuda.device_count()
    if world not in (2, 4) or torch.cuda.device_count() != world:
        parser.error("Exactly 2 or 4 allocated visible GPUs are required")
    if options.max_iter != 20000 or options.workers < 0 or options.val_limit < 0:
        parser.error("The fixed source budget is 20000; workers and val-limit must be nonnegative")
    if not options.weights.is_file():
        parser.error(f"Missing official ImageNet initialization: {options.weights}")
    options.output = options.output.resolve()
    if not options.output.is_relative_to(WORK / "runs"):
        parser.error("Output must remain in the private joint-pretraining runs directory")
    if options.resume:
        if not (options.output / "model_last.pth").is_file():
            parser.error("Resume requires the existing model_last.pth checkpoint")
    elif options.output.exists() and any(options.output.iterdir()):
        parser.error("Fresh runs require an empty output directory")
    options.output.mkdir(parents=True, exist_ok=True)
    with socket.socket() as handle:
        handle.bind(("127.0.0.1", 0))
        port = handle.getsockname()[1]
    mp.spawn(worker, args=(world, options, port), nprocs=world, join=True)


if __name__ == "__main__":
    main()
