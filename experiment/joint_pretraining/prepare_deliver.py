"""Acquire the official DELIVER archive and retain only RGB/LiDAR/semantic train+val.

The compressed archive is retained for reproducibility. No pretrained model is
downloaded by this script. Run inside the shared CAFuser Python environment.
"""
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import tarfile
import time

import requests

URL = "https://huggingface.co/datasets/InSAI-Lab/DELIVER/resolve/main/DELIVER.tar.gz"
ARCHIVE_BYTES = 13_117_650_134
ARCHIVE_SHA256 = "ad3021b2eb378118e318636fca9b3c0e24be44d308535ed9da785a3d14fbee71"
COMPRESSED_BUDGET_BYTES = 30_000_000_000
CONDITIONS = {"cloud", "fog", "night", "rain", "sun"}
MODALITIES = {"img", "lidar", "semantic"}
MODALITY_SUFFIXES = {"img": "_rgb_front.png", "lidar": "_lidar_front.png",
                     "semantic": "_semantic_front.png"}
EXPECTED = {"train": 3983, "val": 2005}


def atomic_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def check_archive_budget(archive, partial):
    others = sum(path.stat().st_size for path in archive.parent.rglob("*")
                 if path.is_file() and path not in {archive, partial})
    if others + ARCHIVE_BYTES > COMPRESSED_BUDGET_BYTES:
        raise RuntimeError(
            f"Compressed archive budget exceeded: other files {others:,} + "
            f"DELIVER {ARCHIVE_BYTES:,} > {COMPRESSED_BUDGET_BYTES:,} bytes")


def download(archive):
    archive.parent.mkdir(parents=True, exist_ok=True)
    partial = archive.with_name(archive.name + ".part")
    check_archive_budget(archive, partial)
    if archive.exists():
        if archive.stat().st_size != ARCHIVE_BYTES:
            raise RuntimeError(f"Existing archive has the wrong size: {archive}")
        if sha256(archive) != ARCHIVE_SHA256:
            raise RuntimeError(f"Existing archive failed SHA256: {archive}")
        print("Existing DELIVER archive: SHA256 PASS", flush=True)
        return

    session = requests.Session()
    for attempt in range(8):
        start = partial.stat().st_size if partial.exists() else 0
        if start > ARCHIVE_BYTES:
            raise RuntimeError(f"Partial download is too large: {partial}")
        if start == ARCHIVE_BYTES:
            break
        headers = {"Range": f"bytes={start}-"} if start else {}
        print(f"DELIVER download attempt {attempt + 1}; resuming at {start:,} bytes", flush=True)
        try:
            with session.get(URL, headers=headers, stream=True, timeout=(30, 120)) as response:
                response.raise_for_status()
                if start:
                    match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)",
                                         response.headers.get("Content-Range", ""))
                    if response.status_code != 206 or not match:
                        raise RuntimeError("Server did not honor the resume range; partial file preserved")
                    if int(match.group(1)) != start or int(match.group(3)) != ARCHIVE_BYTES:
                        raise RuntimeError("Unexpected HTTP Content-Range; partial file preserved")
                received = start
                last_report = time.monotonic()
                with partial.open("ab" if start else "wb") as stream:
                    for block in response.iter_content(8 * 1024 * 1024):
                        if not block:
                            continue
                        if received + len(block) > ARCHIVE_BYTES:
                            raise RuntimeError("Remote archive exceeds the verified size")
                        stream.write(block)
                        received += len(block)
                        if time.monotonic() - last_report > 20:
                            print(f"DELIVER: {received / 1e9:.2f}/{ARCHIVE_BYTES / 1e9:.2f} GB", flush=True)
                            last_report = time.monotonic()
            if partial.stat().st_size == ARCHIVE_BYTES:
                break
        except requests.RequestException as error:
            print(f"Download interrupted: {error}; retrying the saved partial file", flush=True)
        if attempt < 7:
            time.sleep(min(5 * (attempt + 1), 30))
    else:
        raise RuntimeError("DELIVER download incomplete after retries; rerun to resume")

    if partial.stat().st_size != ARCHIVE_BYTES:
        raise RuntimeError("Incomplete DELIVER download; partial file preserved")
    print("Verifying DELIVER archive SHA256 ...", flush=True)
    if sha256(partial) != ARCHIVE_SHA256:
        raise RuntimeError("DELIVER archive SHA256 mismatch; partial file preserved for inspection")
    partial.replace(archive)
    print("DELIVER archive SHA256: PASS", flush=True)


def selected_parts(name):
    path = PurePosixPath(name)
    if path.is_absolute() or ".." in path.parts:
        raise RuntimeError(f"Unsafe archive path: {name}")
    parts = path.parts
    if (len(parts) >= 6 and parts[0] == "DELIVER" and parts[1] in MODALITIES
            and parts[2] in CONDITIONS and parts[3] in EXPECTED
            and parts[-1].endswith(MODALITY_SUFFIXES[parts[1]])):
        return parts
    return None


def extract_selected(archive, destination, max_extracted_bytes):
    counts = Counter()
    bytes_by_modality = Counter()
    total = 0
    destination.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive, mode="r|gz") as source:
        for member in source:
            parts = selected_parts(member.name)
            if parts is None:
                continue
            if not member.isfile():
                raise RuntimeError(f"Selected archive entry is not a regular file: {member.name}")
            total += member.size
            if total > max_extracted_bytes:
                raise RuntimeError(f"Selected data exceeds extraction budget {max_extracted_bytes:,} bytes")
            # Strip the archive's DELIVER prefix, preserving modality/weather/split.
            target = destination.joinpath(*parts[1:])
            if not target.resolve().is_relative_to(destination.resolve()):
                raise RuntimeError(f"Archive path escapes the output directory: {member.name}")
            if not target.is_file() or target.stat().st_size != member.size:
                target.parent.mkdir(parents=True, exist_ok=True)
                temporary = target.with_name(target.name + ".partial")
                with source.extractfile(member) as stream, temporary.open("wb") as output:
                    shutil.copyfileobj(stream, output, length=1024 * 1024)
                if temporary.stat().st_size != member.size:
                    raise RuntimeError(f"Incomplete extracted file: {member.name}")
                temporary.replace(target)
            counts[f"{parts[1]}/{parts[3]}"] += 1
            bytes_by_modality[parts[1]] += member.size
            if sum(counts.values()) % 1000 == 0:
                print(f"Extracted/verified {sum(counts.values()):,} selected files; {total / 1e9:.2f} GB", flush=True)
    for modality in MODALITIES:
        for split, expected in EXPECTED.items():
            if counts[f"{modality}/{split}"] != expected:
                raise RuntimeError(f"Unexpected DELIVER file count for {modality}/{split}: {counts}")
    return {"selected_files": dict(counts), "selected_bytes": total,
            "selected_bytes_by_modality": dict(bytes_by_modality)}


def inspect_extracted(destination, max_extracted_bytes):
    """Rebuild extraction statistics without decompressing an already-extracted tar."""
    counts = Counter()
    bytes_by_modality = Counter()
    total = 0
    destination = destination.resolve()
    for modality in MODALITIES:
        for path in (destination / modality).rglob("*.png"):
            relative = path.relative_to(destination)
            parts = selected_parts("DELIVER/" + relative.as_posix())
            if parts is None:
                continue
            if path.is_symlink() or not path.resolve().is_relative_to(destination):
                raise RuntimeError(f"Unexpected link in extracted dataset: {path}")
            size = path.stat().st_size
            if size <= 0:
                raise RuntimeError(f"Empty extracted image: {path}")
            total += size
            if total > max_extracted_bytes:
                raise RuntimeError("Existing selected data exceeds the extraction budget")
            counts[f"{modality}/{parts[3]}"] += 1
            bytes_by_modality[modality] += size
    for modality in MODALITIES:
        for split, expected in EXPECTED.items():
            if counts[f"{modality}/{split}"] != expected:
                raise RuntimeError(f"Existing selected data is incomplete: {counts}; rerun without --reuse-extracted")
    return {"selected_files": dict(counts), "selected_bytes": total,
            "selected_bytes_by_modality": dict(bytes_by_modality),
            "extraction_mode": "validated_existing_files"}


def prune_unused_color(destination):
    """Remove only the optional LiDAR color visualization beside a valid raw PNG."""
    destination = destination.resolve()
    candidates = []
    for path in (destination / "lidar").rglob("*_lidar_front_color.png"):
        relative = path.relative_to(destination)
        raw_name = path.name.removesuffix("_color.png") + ".png"
        raw = path.with_name(raw_name)
        if selected_parts("DELIVER/" + raw.relative_to(destination).as_posix()) is None:
            continue
        if (path.is_symlink() or raw.is_symlink()
                or not path.resolve().is_relative_to(destination)
                or not raw.resolve().is_relative_to(destination) or not raw.is_file()):
            raise RuntimeError(f"Cannot safely prune unused color representation: {relative}")
        candidates.append((path, path.stat().st_size))
    total = sum(size for _, size in candidates)
    for path, _ in candidates:
        path.unlink()
    print(f"Pruned {len(candidates):,} unused LiDAR color visualizations ({total:,} bytes)", flush=True)
    return {"files": len(candidates), "bytes": total,
            "filename_suffix": "_lidar_front_color.png"}


def build_manifests(data, manifests):
    from PIL import Image
    result = {}
    conditions = {}
    combined = {}
    for split, expected in EXPECTED.items():
        records = []
        condition_counts = Counter()
        for rgb in sorted((data / "img").glob(f"*/{split}/*/*_rgb_front.png")):
            relative = rgb.relative_to(data / "img")
            lidar = data / "lidar" / relative.parent / relative.name.replace("_rgb", "_lidar")
            label = data / "semantic" / relative.parent / relative.name.replace("_rgb", "_semantic")
            for path in (rgb, lidar, label):
                if not path.is_file():
                    raise FileNotFoundError(path)
                with Image.open(path) as image:
                    if image.size != (1042, 1042):
                        raise RuntimeError(f"Unexpected DELIVER geometry {image.size}: {path}")
            records.append({"id": "deliver/" + relative.with_suffix("").as_posix(),
                            "dataset": "deliver", "split": split,
                            "rgb": str(rgb.resolve()), "lidar": str(lidar.resolve()),
                            "label": str(label.resolve())})
            condition_counts[relative.parts[0]] += 1
        if len(records) != expected or len({record["id"] for record in records}) != expected:
            raise RuntimeError(f"Expected {expected} unique DELIVER {split} samples, found {len(records)}")
        atomic_json(manifests / f"deliver_{split}.json", records)
        combined[split] = records
        result[split] = len(records)
        conditions[split] = dict(condition_counts)
    atomic_json(manifests / "deliver.json", combined)
    return {"manifest_counts": result, "conditions": conditions}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, default=Path(os.environ["JOINT_WORK"]))
    parser.add_argument("--max-extracted-gb", type=float, default=30.0)
    parser.add_argument("--reuse-extracted", action="store_true",
                        help="Verify existing selected files and skip tar decompression")
    parser.add_argument("--prune-unused-color", action="store_true",
                        help="Remove only previously extracted optional LiDAR color visualizations")
    options = parser.parse_args()
    work = options.work.resolve()
    if not work.is_relative_to(Path(os.environ["JOINT_WORK"]).resolve()):
        parser.error("DELIVER output must stay inside JOINT_WORK")
    archive = work / "archives/DELIVER.tar.gz"
    download(archive)
    inspect = inspect_extracted if options.reuse_extracted else extract_selected
    if options.reuse_extracted:
        extraction = inspect(work / "data/deliver", int(options.max_extracted_gb * 1e9))
    else:
        extraction = inspect(archive, work / "data/deliver", int(options.max_extracted_gb * 1e9))
    records = build_manifests(work / "data/deliver", work / "manifests")
    pruned = prune_unused_color(work / "data/deliver") if options.prune_unused_color else None
    provenance = {
        "prepared_utc": datetime.now(timezone.utc).isoformat(),
        "archive_url": URL, "archive_bytes": ARCHIVE_BYTES,
        "archive_sha256": ARCHIVE_SHA256, "retained_archive": str(archive),
        "compressed_budget_bytes": COMPRESSED_BUDGET_BYTES,
        "native_shape_hw": [1042, 1042],
        "label_mapping": "first channel: 1..25 -> 0..24; 0 and 255 -> ignore 255",
        "lidar_representation": "raw grayscale *_lidar_front.png repeated over 3 channels; excludes optional *_color.png",
        "pruned_unused_color": pruned,
        "lidar_normalization": {"mean": [1.7969494] * 3, "std": [7.78596192] * 3,
                                "source": "CAFuser DELIVER configuration; after 3x3 max dilation"},
        **extraction, **records,
    }
    atomic_json(work / "manifests/deliver_preparation.json", provenance)
    print(json.dumps(provenance, indent=2), flush=True)
    print("DELIVER PREPARATION: PASS", flush=True)


if __name__ == "__main__":
    main()
