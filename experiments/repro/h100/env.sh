#!/usr/bin/env bash
# Source this in a fresh shell. No clock or power controls.
export H100_TOOLS="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export STUDY_RUN="${STUDY_RUN:-$(cd "$H100_TOOLS/../../.." && pwd)/work/h100-825}"
export MERGE_DATA="$STUDY_RUN/data" MERGE_CACHE="$STUDY_RUN/cache"
export PILOT_DATA="$STUDY_RUN/assets" TRANSFER_CACHE="$STUDY_RUN/transfer"
export GEN="$STUDY_RUN/tlgen" CUDA_VISIBLE_DEVICES=""
export TRANSFER_RAW="$STUDY_RUN/source/experiments/transfer/results/raw"
cd "$STUDY_RUN/source" || return 1
source "$STUDY_RUN/env/bin/activate" || return 1
source "$H100_TOOLS/../h100_pcie.env" || return 1
source experiments/merge/env.sh || return 1
test "$TORCH_CUDA_ARCH_LIST" = 9.0 || { echo 'Port the measurement copy first' >&2; return 1; }
