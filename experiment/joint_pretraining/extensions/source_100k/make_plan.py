"""Record the local 20k source checkpoint and inputs for the optional 100k continuation."""
import argparse
import hashlib
import json
import os
from pathlib import Path

def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as fp:
        for block in iter(lambda: fp.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-run", required=True, type=Path)
    args = parser.parse_args()
    root = Path(os.environ["JOINT_WORK"]).resolve()
    run = args.source_run.resolve()
    config = json.loads((run / "config.json").read_text())
    audit = json.loads((root / "manifests/joint_backbone_transfer.json").read_text())
    if audit["completed_iterations"] != 20_000 or config["max_iter"] != 20_000:
        parser.error("A completed 20k source stage is required.")
    checkpoint = run / "model_last.pth"
    backbone = root / "checkpoints/joint_backbone_only.pth"
    if digest(backbone) != audit["sha256"]:
        parser.error("The transferred backbone does not match its source audit.")
    protected = dict(config["input_files"])
    protected[str(checkpoint)] = digest(checkpoint)
    protected[str(backbone)] = audit["sha256"]
    plan = {"source_config":config, "parent_checkpoint":str(checkpoint),
            "parent_sha256":protected[str(checkpoint)], "parent_backbone_sha256":audit["sha256"],
            "protected_files":protected}
    path = Path(__file__).resolve().parent / "manifests/continuation_plan.json"
    path.parent.mkdir(exist_ok=True)
    if path.exists():
        if json.loads(path.read_text()) != plan:
            parser.error("The existing plan belongs to different source artifacts.")
    else:
        path.write_text(json.dumps(plan, indent=2) + "\n")
    print(path)

if __name__ == "__main__":
    main()
