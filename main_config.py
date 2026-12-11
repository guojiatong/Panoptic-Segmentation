#!/usr/bin/env python3
"""Prepare a code-only training directory and run the selected MUSES recipe."""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import tempfile

ROOT = Path(__file__).resolve().parent
REGISTRY = ROOT / "config/recipes.json"
PINS = {
    "CAFuser": ("CAFUSER_ROOT", "c8de6af47e05fab751e29ab519e61b3de2817904", "cafuser", "train_net.py"),
    "DGFusion": ("DGFUSION_ROOT", "cc7f1232c0c667b777c982a7030cce19f5fe524c", "dgfusion", "test_net.py"),
}
CONFIG_FILE = {
    "cafuser": "CAFuser/configs/muses/swin/cafuser_swin_tiny_bs8_180k_muses_clre.yaml",
    "depth": "DGFusion/configs/muses/swin/dgfusion_swin_tiny_bs8_180k_muses_clre.yaml",
}

def export_upstream(name, work):
    variable, commit, package, entry = PINS[name]
    if not os.environ.get(variable):
        raise ValueError(f"Set {variable} to a local checkout of {name}.")
    checkout = Path(os.environ[variable]).expanduser().resolve()
    archive = subprocess.check_output(["git", "-C", str(checkout), "archive", commit, package, "configs", entry])
    with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
        for member in tar:
            relative = Path(member.name)
            if not member.isfile() or relative.suffix not in {".py", ".yaml", ".yml"}:
                continue
            if relative.is_absolute() or ".." in relative.parts:
                raise ValueError(f"Unexpected archive path {relative}")
            dest = work / name / relative
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(tar.extractfile(member).read())
    if name == "CAFuser":
        for subdir, env in (("OneFormer", "ONEFORMER_ROOT"), ("detectron2", "DETECTRON2_ROOT")):
            dep = Path(os.environ.get(env, checkout / subdir)).expanduser().resolve()
            if dep.is_dir():
                (work / name / subdir).symlink_to(dep, target_is_directory=True)

def prepare(recipe, work, historical):
    patches = []
    if recipe.get("patch"):
        patches.append((".", recipe["patch"]))
    if recipe.get("apply_spatial_fix") and not historical:
        patches.append(("DGFusion", "models/patches/spatial_fusion.patch"))
    files = recipe["files"]
    inputs = sorted({recipe["config"], *files.values(), *(path for _,path in patches)})
    signature = hashlib.sha256(json.dumps([recipe, historical, PINS], sort_keys=True).encode())
    for name in inputs:
        signature.update((ROOT / name).read_bytes())
    marker = ".training-recipe"
    identity = signature.hexdigest()
    if work.exists():
        if (work / marker).is_file() and (work / marker).read_text().strip() == identity:
            return
        raise ValueError(f"Use a new work directory for this recipe or code version: {work}")
    work.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".prepare-",dir=work.parent) as tmp:
        stage = Path(tmp) / "work"
        stage.mkdir()
        export_upstream("CAFuser", stage)
        if recipe["framework"] == "depth":
            export_upstream("DGFusion", stage)
        for directory, patch in patches:
            subprocess.run(["git","apply","--no-index",str(ROOT / patch)],cwd=stage / directory,check=True)
        for dest, source in files.items():
            path = stage / dest
            path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / source, path)
        config = stage / CONFIG_FILE[recipe["framework"]]
        shutil.copyfile(ROOT / recipe["config"],config)
        (stage / marker).write_text(identity+"\n")
        stage.rename(work)

def normalize_arguments(args):
    paths = {"--weights", "--output", "--splits", "--backbone-weights", "--model-weights"}
    result = list(args)
    for i, arg in enumerate(result):
        option, equals, value = arg.partition("=")
        if option in paths:
            if equals and value:
                result[i] = option + "=" + str(Path(value).expanduser().resolve())
            elif not equals and i+1 < len(result) and result[i+1]:
                result[i+1] = str(Path(result[i+1]).expanduser().resolve())
    return result

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--list", action="store_true", help="List available MUSES configurations.")
    parser.add_argument("--config", type=Path, help="A YAML file listed by --list.")
    parser.add_argument("--work-dir", type=Path, help="A separate directory for this model and configuration.")
    parser.add_argument("--prepare-only", action="store_true", help="Materialize the code without importing GPU libraries.")
    parser.add_argument("--as-trained-fusion", action="store_true", help="Use the recorded fusion implementation for a historical depth run.")
    parser.add_argument("trainer_args", nargs=argparse.REMAINDER, help="Pass native trainer options after --.")
    opts = parser.parse_args()
    recipes = json.loads(REGISTRY.read_text())
    if opts.list:
        for recipe in recipes.values():
            print(recipe["config"])
        return
    if not opts.config or not opts.work_dir:
        parser.error("--config and --work-dir are required")
    by_config = {(ROOT / r["config"]).resolve(): r for r in recipes.values()}
    config = opts.config.expanduser().resolve()
    if config not in by_config:
        parser.error("Choose a configuration printed by --list")
    recipe = by_config[config]
    work = opts.work_dir.expanduser().resolve()
    args = list(opts.trainer_args)
    if args[:1] == ["--"]:
        args = args[1:]
    if recipe.get("resume_only") and not opts.prepare_only and "--resume" not in args and "--help" not in args:
        parser.error("This continuation entry point requires --resume and its matching checkpoint.")
    try:
        prepare(recipe,work,opts.as_trained_fusion)
    except (ValueError,OSError,subprocess.CalledProcessError) as e:
        parser.exit(1,f"Could not prepare {work}: {e}\n")
    if opts.prepare_only:
        print(work)
        return
    env = dict(os.environ)
    env.update(recipe.get("environment",{}))
    for key in ("DETECTRON2_DATASETS","MUSES_ROOT","DGFUSION_DISTILL_CACHE","ONEFORMER_ROOT","DETECTRON2_ROOT"):
        if env.get(key):
            env[key]=str(Path(env[key]).expanduser().resolve())
    env.setdefault("WANDB_MODE","disabled")
    env.setdefault("WANDB_DISABLE_GIT","true")
    env.setdefault("WANDB_PROGRAM_RELPATH",recipe["entry"])
    if "DETECTRON2_DATASETS" in env:
        env.setdefault("MUSES_ROOT",str(Path(env["DETECTRON2_DATASETS"]) / "muses"))
    modules = [work,work/"CAFuser",work/"CAFuser/OneFormer",work/"CAFuser/detectron2"]
    if recipe["framework"]=="depth":
        modules.append(work/"DGFusion")
    parent = [str(Path(p).resolve()) for p in env.get("PYTHONPATH","").split(os.pathsep) if p]
    env["PYTHONPATH"]=os.pathsep.join([*(str(p) for p in modules),*parent])
    if recipe.get("joint"):
        env.update(JOINT_WORK=str(work),TRANSFER_WORK=str(work),TRANSFER_REPO=str(work/"CAFuser"))
    command=[sys.executable,"-u",str(work/recipe["entry"]),*recipe["flags"],*normalize_arguments(args)]
    os.chdir(work/"CAFuser")
    os.execve(sys.executable,command,env)

if __name__=="__main__":
    main()
