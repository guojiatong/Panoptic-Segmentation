#!/usr/bin/env bash
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
backbone="${1:?Usage: run_dgfusion_lab.sh dinov3|sam3|sam3_corrected [--resume]}"
shift
case "$backbone" in
    dinov3) weights="$root/weights/dinov3_convnext_tiny.safetensors" ;;
    sam3|sam3_corrected) weights="$root/weights/sam3.pt" ;;
    *) printf 'Unsupported backbone: %s\n' "$backbone" >&2; exit 2 ;;
esac
test -s "$weights"

exec 9>"$root/.training.lock"
flock -n 9 || { printf 'A training process already holds %s/.training.lock\n' "$root" >&2; exit 2; }

if [[ $# -eq 0 && ( -e "$root/run/model_last.pth" || -e "$root/run/model_best.pth" ) ]]; then
    printf 'Use --resume with the existing training results\n' >&2
    exit 2
fi

patch_is_applied() {
    git -C "$root/$1" apply --reverse --check "$root/$2" >/dev/null 2>&1
}

apply_source_patch() {
    if ! patch_is_applied "$1" "$2"; then
        git -C "$root/$1" apply "$root/$2"
    fi
}

fusion_patch=dgfusion_spatial_fusion.patch
if [[ "$backbone" == "sam3_corrected" ]]; then
    if [[ "${1:-}" == "--resume" ]] && ! patch_is_applied DGFusion "$fusion_patch"; then
        printf 'Resume corrected SAM 3 from its patched checkout\n' >&2
        exit 2
    fi
    apply_source_patch DGFusion "$fusion_patch"
elif [[ -f "$root/$fusion_patch" ]] && patch_is_applied DGFusion "$fusion_patch"; then
    printf 'Use sam3_corrected with the corrected fusion checkout\n' >&2
    exit 2
fi

apply_source_patch DGFusion dgfusion_rgb_camera.patch
if [[ "$backbone" == "sam3" || "$backbone" == "sam3_corrected" ]]; then
    apply_source_patch CAFuser dgfusion_condition_fp32.patch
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
    "${runner[@]}" --preflight --output "$root/preflight-$$"
fi
exec "${runner[@]}" --output "$root/run" "$@"
