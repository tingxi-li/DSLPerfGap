# Source from the staged tree after activating the study Python environment.
: "${ADA_ROOT:?Set the private root containing source, data and assets}"
: "${CUDA_HOME:?Choose a CUDA 12.8.1 toolkit with nvcc 12.8.93}"
: "${VIRTUAL_ENV:?Activate the study environment}"
test -f experiments/merge/env.sh && grep -q 'experiments.ada.guard' experiments/merge/locked.sh || {
    echo "Run inside the staged SM89 measurement tree" >&2
    return 1
}
export ADA_ROOT CUDA_HOME
export MERGE_DATA="$ADA_ROOT/data" MERGE_CACHE="$ADA_ROOT/data/cache"
export PILOT_DATA="$ADA_ROOT/assets" TRANSFER_CACHE="$ADA_ROOT/transfer"
export BAG_REPO="$MERGE_DATA/fbgemm"
export PATH="$CUDA_HOME/bin:$PATH"
export LIBRARY_PATH="$CUDA_HOME/lib64${LIBRARY_PATH:+:$LIBRARY_PATH}"
export GIT_TERMINAL_PROMPT=0 CUDA_VISIBLE_DEVICES="" PYTHONUNBUFFERED=1
source experiments/merge/env.sh || return 1
export CUDA_CACHE_PATH="$MERGE_CACHE/driver" MKL_NUM_THREADS=2
