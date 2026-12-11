#!/usr/bin/env bash
source "${JOINT_WORK:?Set JOINT_WORK}/activate.sh" || return
export CONTINUATION_WORK="$JOINT_WORK/extensions/source_100k"
mkdir -p "$CONTINUATION_WORK"/{runs,logs,manifests,checkpoints,tmp}
