import argparse
import hashlib
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

parser = argparse.ArgumentParser(description="Rebuild the project partitions from the official MUSES validation annotations.")
parser.add_argument("--muses-root", required=True, type=Path)
parser.add_argument("--output", required=True, type=Path)
args = parser.parse_args()
SOURCE = args.muses_root.resolve()
OUTPUT = args.output.resolve()
SEED = 2026

val_path = SOURCE / "gt_panoptic/val.json"
meta_path = SOURCE / "meta.json"
val_bytes = val_path.read_bytes()
meta_bytes = meta_path.read_bytes()
data = json.loads(val_bytes)
meta = json.loads(meta_bytes)

images = data["images"]
annotations = data["annotations"]
image_ids = [image["id"] for image in images]
annotation_ids = [ann["image_id"] for ann in annotations]

assert len(image_ids) == len(set(image_ids)) == 250
assert len(annotation_ids) == len(set(annotation_ids)) == 250
assert set(image_ids) == set(annotation_ids)

groups = defaultdict(list)
for image in images:
    record = meta[image["id"]]
    key = (
        record["weather"].strip().lower(),
        record["time_of_day"].strip().lower(),
    )
    assert key[0] in {"clear", "fog", "rain", "snow"}, key
    assert key[1] in {"day", "night"}, key
    assert Path(image["file_name"]).parts[:3] == ("val", *key)
    groups[key].append(image["id"])

# Allocate exactly 100 development scenes using largest remainders.
keys = sorted(groups)
allocation = {key: 100 * len(groups[key]) // 250 for key in keys}
remaining = 100 - sum(allocation.values())
ranked = sorted(
    keys,
    key=lambda key: (-(100 * len(groups[key]) % 250), key),
)
for key in ranked[:remaining]:
    allocation[key] += 1

rng = random.Random(SEED)
dev_ids = set()
for key in keys:
    candidates = sorted(groups[key])
    rng.shuffle(candidates)
    dev_ids.update(candidates[:allocation[key]])

test_ids = set(image_ids) - dev_ids
assert len(dev_ids) == 100 and len(test_ids) == 150
assert dev_ids.isdisjoint(test_ids)
assert dev_ids | test_ids == set(image_ids)

# Preserve original records and all other top-level JSON fields.
outputs = {}
for name, selected in [("dev100", dev_ids), ("test150", test_ids)]:
    subset = dict(data)
    subset["images"] = [
        image for image in images if image["id"] in selected
    ]
    subset["annotations"] = [
        ann for ann in annotations if ann["image_id"] in selected
    ]
    assert len(subset["images"]) == len(subset["annotations"]) == len(selected)
    outputs[f"{name}.json"] = json.dumps(subset, indent=2) + "\n"
    outputs[f"{name}_ids.txt"] = "\n".join(sorted(selected)) + "\n"

info = {
    "seed": SEED,
    "python_version": sys.version.split()[0],
    "source_split": "official MUSES validation",
    "method": "weather/time_of_day stratification; largest-remainder allocation",
    "development_size": 100,
    "held_out_test_size": 150,
    "source_validation_json": str(val_path),
    "source_validation_sha256": hashlib.sha256(val_bytes).hexdigest(),
    "source_metadata_json": str(meta_path),
    "source_metadata_sha256": hashlib.sha256(meta_bytes).hexdigest(),
    "strata": [
        {
            "weather": key[0],
            "time_of_day": key[1],
            "total": len(groups[key]),
            "development": allocation[key],
            "held_out_test": len(groups[key]) - allocation[key],
        }
        for key in keys
    ],
}
outputs["split_info.json"] = json.dumps(info, indent=2) + "\n"

# Keep existing manifests intact.
OUTPUT.mkdir(parents=True, exist_ok=False)
for name, contents in outputs.items():
    (OUTPUT / name).write_text(contents, encoding="utf-8")
print(f"Wrote {len(dev_ids)} and {len(test_ids)} scenes to {OUTPUT}")
