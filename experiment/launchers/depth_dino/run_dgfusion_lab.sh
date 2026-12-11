#!/usr/bin/env bash
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
backbone="${1:?Usage: run_dgfusion_lab.sh dinov3|sam3 [--resume]}"
shift
case "$backbone" in
    dinov3) weights="$root/weights/dinov3_convnext_tiny.safetensors" ;;
    sam3) weights="$root/weights/sam3.pt" ;;
    *) printf 'Unsupported backbone: %s\n' "$backbone" >&2; exit 2 ;;
esac
test -s "$weights"

exec 9>"$root/.training.lock"
flock -n 9 || { printf 'A training process already holds %s/.training.lock\n' "$root" >&2; exit 2; }

patch="$root/dgfusion_rgb_camera.patch"
if ! git -C "$root/DGFusion" apply --reverse --check "$patch" >/dev/null 2>&1; then
    git -C "$root/DGFusion" apply "$patch"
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
gpu_count=${#devices[@]}

cd "$root/CAFuser"
runner=("$root/env/bin/python" -X faulthandler -u "$root/train_dgfusion_100k.py"
    --backbone "$backbone" --num-gpus "$gpu_count" --weights "$weights" --splits "$root/splits/muses")
if [[ $# -eq 0 ]]; then
    if [[ -e "$root/run/model_last.pth" || -e "$root/run/model_best.pth" ]]; then
        printf 'Use --resume with the existing training results\n' >&2
        exit 2
    fi
    "${runner[@]}" --preflight --output "$root/preflight-$$"
fi
exec "${runner[@]}" --output "$root/run" "$@"
