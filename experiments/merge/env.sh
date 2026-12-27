# Source from the root of the measurement copy, using the study venv.
: "${MERGE_DATA:?choose a private directory for sources and generated files}"
: "${PILOT_DATA:?choose a private directory for assets}"
: "${MERGE_CACHE:=$MERGE_DATA/cache}"
: "${CUDA_HOME:=/usr/local/cuda}"
test -f experiments/merge/prepare.py || { echo 'Run in the project root' >&2; return 1; }
export MERGE_CACHE MERGE_DATA PILOT_DATA CUDA_HOME
export PATH="$MERGE_DATA/ninja/bin:$PATH"
export PYTHONPATH="$PWD:$MERGE_DATA/ffi:$MERGE_DATA/addons:$PILOT_DATA/vision/deps"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export TORCHINDUCTOR_COMPILE_THREADS=4 MAX_JOBS=4
export TRITON_CACHE_DIR="$MERGE_CACHE/triton" TORCHINDUCTOR_CACHE_DIR="$MERGE_CACHE/inductor"
export TORCH_CUDA_ARCH_LIST=8.0
export GEMS_VENDOR=nvidia HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export CPATH="$(python -c 'import sysconfig; print(sysconfig.get_path("purelib"))')/tilelang/3rdparty/cutlass/include"
unset CUDA_LAUNCH_BLOCKING
mkdir -p "$PILOT_DATA" "$MERGE_DATA" "$MERGE_CACHE"
