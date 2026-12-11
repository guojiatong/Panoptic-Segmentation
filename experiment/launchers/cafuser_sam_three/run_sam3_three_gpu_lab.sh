#!/usr/bin/env bash
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
weights="$root/weights/sam3.pt"
test -s "$weights"

exec 9>"$root/.training.lock"
flock -n 9 || { printf 'A training process already holds %s/.training.lock\n' "$root" >&2; exit 2; }

export DETECTRON2_DATASETS="$root/datasets" MUSES_ROOT="$root/datasets/muses"
export PYTHONPATH="$root:$root/CAFuser:$root/python-packages:$root/CAFuser/OneFormer:$root/CAFuser/detectron2"
export LD_LIBRARY_PATH="$root/env/lib:$root/env/lib/python3.9/site-packages/torch/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export TMPDIR="${CAFUSER_TMPDIR:-/tmp}" XDG_CACHE_HOME="$root/cache"
mkdir -p "$XDG_CACHE_HOME/torch/kernels"
export PYTHONDONTWRITEBYTECODE=1
export WANDB_MODE=disabled WANDB_DISABLE_GIT=true WANDB_PROGRAM_RELPATH=train_sam3_three_gpu.py
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CAFUSER_NUM_GPUS=3
export NCCL_P2P_DISABLE="${NCCL_P2P_DISABLE:-1}"

cd "$root/CAFuser"
runner=("$root/env/bin/python3.9" -X faulthandler -u "$root/train_sam3_three_gpu.py"
    --weights "$weights" --splits "$root/splits/muses")
if [[ "${1:-}" == "--preflight" ]]; then
    exec "${runner[@]}" --preflight --output "$root/preflight-$$"
fi
test -s "$root/run/model_last.pth"
exec "${runner[@]}" --resume --output "$root/run"
