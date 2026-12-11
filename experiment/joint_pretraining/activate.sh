#!/usr/bin/env bash
# Source this in a shell with the training Python/CUDA environment already active.
export JOINT_WORK="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
export TRANSFER_WORK="$JOINT_WORK" TRANSFER_REPO="$JOINT_WORK/CAFuser"
export PYTHONPATH="$JOINT_WORK:$TRANSFER_REPO:$TRANSFER_REPO/OneFormer:$TRANSFER_REPO/detectron2${PYTHONPATH:+:$PYTHONPATH}"
export TORCH_CUDNN_V8_API_DISABLED=1
export WANDB_MODE=disabled WANDB_DISABLE_GIT=true
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p "$JOINT_WORK"/{runs,manifests,checkpoints,archives,logs,tmp}
export TMPDIR="${TMPDIR:-$JOINT_WORK/tmp}"
