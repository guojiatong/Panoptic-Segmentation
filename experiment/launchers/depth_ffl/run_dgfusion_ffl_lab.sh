#!/usr/bin/env bash
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
weights="$root/weights/swin_tiny_patch4_window7_224_22k.pkl"
output="$root/run"
test -s "$weights"

exec 9>"$root/.training.lock"
flock -n 9 || { printf 'A training process already holds %s/.training.lock\n' "$root" >&2; exit 2; }

if [[ "${1:-}" != "--resume" ]]; then
    if [[ -e "$output/model_last.pth" || -e "$output/model_best.pth" ]]; then
        printf 'Use --resume with the existing training results\n' >&2
        exit 2
    fi
    fusion_patch="$root/dgfusion_spatial_fusion.patch"
    if ! git -C "$root/DGFusion" apply --reverse --check "$fusion_patch" >/dev/null 2>&1; then
        git -C "$root/DGFusion" apply "$fusion_patch"
    fi
fi

export DETECTRON2_DATASETS="$root/datasets"
export MUSES_ROOT="$DETECTRON2_DATASETS/muses"
export PYTHONPATH="$root/python-packages:$root/CAFuser/OneFormer:$root/CAFuser/detectron2"
export LD_LIBRARY_PATH="$root/env/lib:$root/env/lib/python3.9/site-packages/torch/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export TMPDIR="$root/tmp" XDG_CACHE_HOME="$root/cache"
mkdir -p "$TMPDIR" "$XDG_CACHE_HOME"
export PYTHONDONTWRITEBYTECODE=1
export WANDB_MODE=disabled WANDB_DISABLE_GIT=true WANDB_PROGRAM_RELPATH=train_dgfusion_100k.py
export CUDA_DEVICE_ORDER=PCI_BUS_ID
if [[ -z ${CUDA_VISIBLE_DEVICES+x} ]]; then
    CUDA_VISIBLE_DEVICES=$(nvidia-smi --query-gpu=index --format=csv,noheader | paste -sd, -)
fi
export CUDA_VISIBLE_DEVICES
IFS=, read -r -a devices <<< "$CUDA_VISIBLE_DEVICES"
export DGFUSION_NUM_GPUS=${#devices[@]}

cd "$root/CAFuser"
runner=("$root/env/bin/python" -X faulthandler -u "$root/train_dgfusion_100k.py"
    --weights "$weights" --splits "$root/splits/muses")
if [[ $# -eq 0 ]]; then
    "${runner[@]}" --preflight --output "$root/preflight-$$"
fi
exec "${runner[@]}" --output "$output" "$@"
