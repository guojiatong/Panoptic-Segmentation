"""Acquire a fixed KITTI-360 subset within the agreed compressed-data budget."""
import argparse
import collections
import concurrent.futures
import hashlib
import io
import json
import math
import os
from pathlib import Path
import threading
import time
import zipfile

import cv2
import numpy as np
from PIL import Image

from range_zip import (RawZipWriter, atomic_bytes, atomic_json, download_small,
                       fetch_compressed, fetch_decoded, zip_index)

BASE = "https://s3.eu-central-1.amazonaws.com/avg-projects/KITTI-360/"
SEMANTICS = BASE + "ed180d24c0a144f2f1ac71c2c655a3e986517ed8/data_2d_semantics.zip"
CALIBRATION = BASE + "384509ed5413ccc81328cf8c55cc6af078b8c444/calibration.zip"
POSES = BASE + "89a6bae3c8a6f789e12de4807fc1e8fdcf182cf4/data_poses.zip"
SEQUENCES = ("0000", "0002", "0003", "0004", "0005", "0006", "0007", "0009", "0010")
_thread = threading.local()
_zip_handles = []
_zip_lock = threading.Lock()


def select_records(lines, count, split):
    groups = collections.defaultdict(list)
    for line in lines:
        rgb, label = line.split()
        groups[rgb.split("/")[1]].append((rgb, label))
    total = sum(map(len, groups.values()))
    allocation = {seq: math.floor(len(rows) * count / total) for seq, rows in groups.items()}
    order = sorted(groups, key=lambda seq: len(groups[seq]) * count / total - allocation[seq], reverse=True)
    for seq in order[:count - sum(allocation.values())]:
        allocation[seq] += 1
    records = []
    for seq in sorted(groups):
        rows = sorted(groups[seq])
        n = allocation[seq]
        for i in range(n):
            rgb, label = rows[min(len(rows) - 1, math.floor((i + 0.5) * len(rows) / n))]
            frame = Path(rgb).stem
            records.append({"id": seq + "_" + frame, "sequence": seq, "frame": int(frame),
                "split": split, "source_rgb": rgb, "source_label": label,
                "source_lidar": "data_3d_raw/" + seq + "/velodyne_points/data/" + frame + ".bin"})
    assert len(records) == count
    return records, allocation


def plan(work):
    cache = work / "indices/kitti"
    semantic = zip_index(SEMANTICS, cache)
    selected, allocation = [], {}
    for split, count, expected in (("train", 5000, 49004), ("val", 500, 12276)):
        name = "data_2d_semantics/train/2013_05_28_drive_" + split + "_frames.txt"
        lines = fetch_decoded(semantic, name).decode().splitlines()
        assert len(lines) == expected
        rows, allocation[split] = select_records(lines, count, split)
        selected.extend(rows)
    assert len({record["id"] for record in selected}) == 5500
    sequences = sorted({record["sequence"] for record in selected})

    def index_source(task):
        seq, modality = task
        url = BASE + ("data_2d_raw/" + seq + "_image_00.zip" if modality == "rgb"
                      else "data_3d_raw/" + seq + "_velodyne.zip")
        return (seq, modality), zip_index(url, cache)

    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
        indices = dict(pool.map(index_source, [(seq, modality) for seq in sequences for modality in ("rgb", "lidar")]))
    entries = []
    for record in selected:
        for modality in ("rgb", "lidar", "label"):
            destination = record["source_" + modality]
            if modality == "label":
                index, source_name = semantic, destination
            else:
                index = indices[(record["sequence"], modality)]
                source_name = destination.split("/", 1)[1]
            info = index["members"][source_name]
            entries.append({"name": destination, "source_name": source_name,
                            "url": index["url"], "info": info})
    compressed = sum(entry["info"]["compressed"] for entry in entries)
    uncompressed = sum(entry["info"]["size"] for entry in entries)
    sources = {index["url"]: {"bytes": index["size"], "etag": index["etag"]}
               for index in [semantic] + list(indices.values())}
    result = {"selection": "official frame splits; proportional sequence allocation, largest remainder; evenly spaced sorted frames",
              "train": 5000, "val": 500, "allocation": allocation,
              "compressed_payload_bytes": compressed, "uncompressed_member_bytes": uncompressed,
              "sources": sources, "records": selected, "entries": entries}
    path = work / "manifests/kitti_acquisition_plan.json"
    if path.is_file():
        old = json.loads(path.read_text())
        assert old == result, "Source or deterministic selection changed; inspect before resuming"
    else:
        atomic_json(path, result)
    print(f"KITTI plan: 5000 train / 500 val; original compressed payload {compressed / 1e9:.3f} GB", flush=True)
    return result


def compressed_budget(work, kitti_bytes, reserve, budget):
    own = {"kitti_subset.zip", "kitti_calibration.zip", "kitti_poses.zip"}
    others = sum(path.stat().st_size for path in (work / "archives").glob("*")
                 if path.is_file() and path.name not in own
                 and not path.name.startswith("kitti_subset.transaction"))
    # Reserve the complete DELIVER release even while its download is incomplete.
    projected = max(others, reserve) + kitti_bytes + 16_000_000
    if projected > budget:
        raise RuntimeError(f"Compressed dataset budget exceeded: {projected} > {budget}")


def download(work, selected, args):
    destination = work / "archives/kitti_subset.zip"
    # ZIP headers/central directory are below 10 MB for these 16,500 files.
    compressed_budget(work, selected["compressed_payload_bytes"] + 10_000_000,
                      args.deliver_reserve, args.archive_budget)
    writer = RawZipWriter(destination)
    requested = {entry["name"] for entry in selected["entries"]}
    assert set(writer.existing) <= requested, "Subset archive contains unplanned files"
    missing = []
    for entry in selected["entries"]:
        if entry["name"] in writer.existing:
            assert writer.existing[entry["name"]] == (entry["info"]["crc"], entry["info"]["size"])
        else:
            missing.append(entry)
    print(f"KITTI retained ZIP: {len(writer.existing)} present / {len(missing)} missing members", flush=True)
    started = time.monotonic()

    def fetch(entry):
        return entry["name"], entry["info"], fetch_compressed(entry["url"], entry["source_name"], entry["info"])

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.download_workers) as pool:
        for offset in range(0, len(missing), 48):
            batch = missing[offset:offset + 48]
            payloads = list(pool.map(fetch, batch))
            writer.append(payloads)
            compressed_budget(work, destination.stat().st_size, args.deliver_reserve, args.archive_budget)
            print(f"KITTI download: {len(writer.existing)}/{len(requested)} members; "
                  f"{destination.stat().st_size / 1e9:.3f} GB; {time.monotonic() - started:.0f}s", flush=True)
    assert set(writer.existing) == requested
    download_small(CALIBRATION, work / "archives/kitti_calibration.zip")
    download_small(POSES, work / "archives/kitti_poses.zip")
    digest = hashlib.sha256()
    with destination.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    atomic_json(work / "manifests/kitti_archive.json", {
        "path": str(destination), "bytes": destination.stat().st_size,
        "sha256": digest.hexdigest(), "members": len(requested),
        "compression": "Original verified compressed member payloads, repackaged without recompression",
        "original_compressed_payload_bytes": selected["compressed_payload_bytes"],
        "sources": selected["sources"],
    })


def matrix_text(text, rows, columns):
    return np.fromstring(text, sep=" ", dtype=np.float64).reshape(rows, columns)


def calibration_and_poses(work):
    with zipfile.ZipFile(work / "archives/kitti_calibration.zip") as archive:
        def member(suffix):
            names = [name for name in archive.namelist() if name.endswith(suffix)]
            assert len(names) == 1
            return archive.read(names[0]).decode()
        camera_to_velo = np.eye(4)
        camera_to_velo[:3] = matrix_text(member("calib_cam_to_velo.txt"), 3, 4)
        by_name = {line.split(":", 1)[0]: line.split(":", 1)[1].strip()
                   for line in member("calib_cam_to_pose.txt").splitlines() if ":" in line}
        camera_to_pose = np.eye(4)
        camera_to_pose[:3] = matrix_text(by_name["image_00"], 3, 4)
        perspective = {line.split(":", 1)[0]: line.split(":", 1)[1].strip()
                       for line in member("perspective.txt").splitlines() if ":" in line}
        projection = matrix_text(perspective["P_rect_00"], 3, 4)
        rectification = np.eye(4)
        rectification[:3, :3] = matrix_text(perspective["R_rect_00"], 3, 3)
        width, height = map(int, map(float, perspective["S_rect_00"].split()))
    velo_to_pose = camera_to_pose @ np.linalg.inv(camera_to_velo)
    velo_to_rect = rectification @ np.linalg.inv(camera_to_velo)
    poses = {}
    with zipfile.ZipFile(work / "archives/kitti_poses.zip") as archive:
        for name in archive.namelist():
            if not name.endswith("/poses.txt"):
                continue
            seq = name.split("/")[-2]
            data = np.loadtxt(io.BytesIO(archive.read(name)))
            frame_poses = {}
            for row in data:
                transform = np.eye(4)
                transform[:3] = row[1:].reshape(3, 4)
                frame_poses[int(row[0])] = transform
            poses[seq] = frame_poses
    audit = {"camera": "image_00 rectified", "width": width, "height": height,
             "K": projection[:3, :3].tolist(), "velo_to_rect": velo_to_rect.tolist(),
             "velo_to_pose": velo_to_pose.tolist(), "pose_counts": {seq: len(v) for seq, v in poses.items()}}
    atomic_json(work / "manifests/kitti_calibration.json", audit)
    return projection[:3, :3], velo_to_rect, velo_to_pose, poses, width, height


def deskew(points, frame, poses, velo_to_pose):
    relative = np.eye(4)
    available = False
    if frame in poses:
        if frame == 1 and frame + 1 in poses:
            relative = np.linalg.inv(poses[frame + 1]) @ poses[frame]
            available = True
        elif frame != 1 and frame - 1 in poses:
            relative = np.linalg.inv(poses[frame]) @ poses[frame - 1]
            available = True
    delta = np.linalg.inv(velo_to_pose) @ relative @ velo_to_pose
    rotation = cv2.Rodrigues(delta[:3, :3])[0].reshape(3)
    translation = delta[:3, 3]
    xyz = points[:, :3].astype(np.float64)
    fraction = np.arctan2(xyz[:, 1], xyz[:, 0]) / (2 * np.pi)
    magnitude = np.linalg.norm(rotation)
    if magnitude > 1e-10:
        axis = rotation / magnitude
        theta = fraction * magnitude
        cosine, sine = np.cos(theta)[:, None], np.sin(theta)[:, None]
        xyz = (xyz * cosine + np.cross(axis, xyz) * sine
               + (xyz @ axis)[:, None] * axis * (1 - cosine))
    xyz += fraction[:, None] * translation
    return xyz, available


def local_archive(path):
    if not hasattr(_thread, "archive"):
        _thread.archive = zipfile.ZipFile(path)
        with _zip_lock:
            _zip_handles.append(_thread.archive)
    return _thread.archive


def projection_record(record, work, calibration):
    K, velo_to_rect, velo_to_pose, pose_dict, width, height = calibration
    archive = local_archive(work / "archives/kitti_subset.zip")
    rgb_bytes = archive.read(record["source_rgb"])
    label_bytes = archive.read(record["source_label"])
    with Image.open(io.BytesIO(rgb_bytes)) as rgb:
        assert rgb.size == (width, height)
    with Image.open(io.BytesIO(label_bytes)) as label:
        assert label.size == (width, height)
        assert np.asarray(label).ndim == 2
    raw = np.frombuffer(archive.read(record["source_lidar"]), dtype="<f4").reshape(-1, 4)
    assert np.isfinite(raw).all()
    xyz, compensated = deskew(raw, record["frame"], pose_dict[record["sequence"]], velo_to_pose)
    camera = xyz @ velo_to_rect[:3, :3].T + velo_to_rect[:3, 3]
    camera = camera[np.isfinite(camera).all(axis=1) & (camera[:, 2] > 0)]
    projected = camera @ K.T
    u = np.rint(projected[:, 0] / projected[:, 2]).astype(np.int64)
    v = np.rint(projected[:, 1] / projected[:, 2]).astype(np.int64)
    keep = (u >= 0) & (u < width) & (v >= 0) & (v < height)
    z = camera[keep, 2].astype(np.float32)
    depth = np.full(width * height, np.inf, dtype=np.float32)
    np.minimum.at(depth, v[keep] * width + u[keep], z)
    depth = depth.reshape(height, width)
    valid = np.isfinite(depth)
    assert valid.sum() > 100, f"Too few projected pixels: {record['id']}"
    encoded = np.zeros((height, width), dtype=np.uint8)
    encoded[valid] = np.clip(np.rint(np.minimum(depth[valid], 80.0) * (255.0 / 80.0)), 1, 255).astype(np.uint8)
    lidar = np.repeat(encoded[:, :, None], 3, axis=2)
    seq, frame = record["sequence"], f"{record['frame']:010d}"
    root = work / "data/kitti"
    paths = {kind: root / kind / seq / (frame + ".png") for kind in ("rgb", "lidar", "semantic")}
    atomic_bytes(paths["rgb"], rgb_bytes)
    atomic_bytes(paths["semantic"], label_bytes)
    success, compressed = cv2.imencode(".png", lidar, [cv2.IMWRITE_PNG_COMPRESSION, 3])
    assert success
    atomic_bytes(paths["lidar"], compressed.tobytes())
    return {"id": record["id"], "dataset": "kitti", "split": record["split"],
            "rgb": str(paths["rgb"]), "lidar": str(paths["lidar"]), "label": str(paths["semantic"]),
            "sequence": seq, "frame": record["frame"], "width": width, "height": height,
            "native_projected_pixels": int(valid.sum()), "ego_motion_compensated": bool(compensated)}


def project(work, selected, args):
    cv2.setNumThreads(1)
    calibration = calibration_and_poses(work)
    progress = work / "manifests/kitti_projection_progress.jsonl"
    completed = {}
    if progress.is_file():
        lines = progress.read_text().splitlines()
        for index, line in enumerate(lines):
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                if index != len(lines) - 1:
                    raise
                break
            if all(Path(record[key]).is_file() for key in ("rgb", "lidar", "label")):
                completed[record["id"]] = record
        # Remove an incomplete trailing line before appending resumed progress.
        atomic_bytes(progress, b"".join((json.dumps(r) + "\n").encode() for r in completed.values()))
    pending = [record for record in selected["records"] if record["id"] not in completed]
    started = time.monotonic()
    try:
        with progress.open("a") as output, concurrent.futures.ThreadPoolExecutor(max_workers=args.project_workers) as pool:
            # executor.map retains only compact result records, never raw scan arrays.
            for record in pool.map(lambda r: projection_record(r, work, calibration), pending):
                completed[record["id"]] = record
                output.write(json.dumps(record) + "\n")
                output.flush()
                if len(completed) % 100 == 0 or len(completed) == 5500:
                    os.fsync(output.fileno())
                    print(f"KITTI projection: {len(completed)}/5500; {time.monotonic() - started:.0f}s", flush=True)
    finally:
        for handle in _zip_handles:
            handle.close()
        _zip_handles.clear()
    ordered = [completed[record["id"]] for record in selected["records"]]
    manifests = {split: [record for record in ordered if record["split"] == split] for split in ("train", "val")}
    assert len(manifests["train"]) == 5000 and len(manifests["val"]) == 500
    for split, records in manifests.items():
        atomic_json(work / f"manifests/kitti_{split}.json", records)
    atomic_json(work / "manifests/kitti.json", manifests)
    kernel = np.ones((3, 3), np.uint8)
    indices = np.linspace(0, len(manifests["train"]) - 1, 200, dtype=np.int64)
    total = np.zeros(3, dtype=np.float64)
    squared = np.zeros(3, dtype=np.float64)
    pixels = 0
    for index in indices:
        image = cv2.imread(manifests["train"][index]["lidar"], cv2.IMREAD_COLOR)
        assert image is not None
        image = cv2.dilate(image, kernel).astype(np.float64)
        total += image.sum(axis=(0, 1))
        squared += (image * image).sum(axis=(0, 1))
        pixels += image.shape[0] * image.shape[1]
    mean = total / pixels
    std = np.sqrt(np.maximum(squared / pixels - mean * mean, 1e-12))
    stats = {"mean": mean.tolist(), "std": std.tolist(), "training_frames_sampled": 200,
             "dilation": [3, 3], "includes_unobserved_zero_pixels": True,
             "sample_ids": [manifests["train"][index]["id"] for index in indices]}
    atomic_json(work / "manifests/kitti_stats.json", {"kitti": stats})
    coverage = np.asarray([record["native_projected_pixels"] for record in ordered])
    atomic_json(work / "manifests/kitti_preparation_complete.json", {
        "ready": True, "train": 5000, "val": 500,
        "representation": "Nearest positive camera-Z depth; clip80m, round255*z/80, valid minimum1; repeated three uint8 channels; zero=no return",
        "deskew": "Official KITTI-360 curl formula, per-point azimuth; poses previous/current delta; identity when unavailable",
        "projection": "K_rect00 @ R_rect00 @ inverse(T_camera00_to_velodyne); nearest Z for duplicate pixels",
        "motion_compensated_frames": sum(record["ego_motion_compensated"] for record in ordered),
        "projected_pixels_min_median_max": [int(coverage.min()), float(np.median(coverage)), int(coverage.max())],
        "normalization": stats,
    })
    print("KITTI acquisition, projection, manifests, and training-only statistics: PASS", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("plan", "download", "project", "all"), default="all")
    parser.add_argument("--download-workers", type=int, default=12)
    parser.add_argument("--project-workers", type=int, default=6)
    parser.add_argument("--archive-budget", type=int, default=30_000_000_000)
    parser.add_argument("--deliver-reserve", type=int, default=13_200_000_000)
    args = parser.parse_args()
    work = Path(os.environ["JOINT_WORK"]).resolve()
    for directory in ("archives", "indices/kitti", "manifests", "data/kitti"):
        (work / directory).mkdir(parents=True, exist_ok=True)
    if args.stage == "project":
        selected = json.loads((work / "manifests/kitti_acquisition_plan.json").read_text())
    else:
        selected = plan(work)
    compressed_budget(work, selected["compressed_payload_bytes"] + 10_000_000,
                      args.deliver_reserve, args.archive_budget)
    if args.stage in ("download", "all"):
        download(work, selected, args)
    if args.stage in ("project", "all"):
        project(work, selected, args)


if __name__ == "__main__":
    main()
