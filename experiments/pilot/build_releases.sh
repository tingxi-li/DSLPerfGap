#!/usr/bin/env bash
# Run at repository root in the isolated canonical environment, after setting
# up the 0.1.11 overlay. No GPU or installation into the main env is required.
set -euo pipefail
ulimit -c 0
export CUDA_VISIBLE_DEVICES='' _LSE_REEXEC=1 OMP_NUM_THREADS=1
export PILOT_DATA="${PILOT_DATA:-/tmp/dslpilot-data}"
export PILOT_ALT="${PILOT_ALT:-/tmp/dslpilot-alt}"
export LD_LIBRARY_PATH="$PILOT_ALT/z3/lib:${LD_LIBRARY_PATH:-}"
mkdir -p "$PILOT_DATA/versions"
if [[ ${1:-} == --setup ]]; then
    python -m pip install --no-deps --target "$PILOT_DATA/ffi-early" apache-tvm-ffi==0.1.1
    python -m pip install --no-deps --target "$PILOT_DATA/ffi-mid" apache-tvm-ffi==0.1.7
    python -m pip install --no-deps --target "$PILOT_DATA/runtime-13" \
        nvidia-cuda-nvrtc==13.0.88 nvidia-cuda-runtime==13.0.88
    for v in 0.1.6.post2 0.1.7 0.1.7.post{1..3} 0.1.{8..10} 0.1.{12..16}; do
        python -m pip install --only-binary=:all: --no-deps \
            --target "$PILOT_DATA/wheel_versions/$v" "tilelang==$v"
    done
fi

build_pilot_release() {
    local version="$1" d="$PILOT_DATA" alt="$PILOT_ALT" folder="$PILOT_DATA/versions"
    local lib="$d/wheel_versions/$version"
    case "$version" in
        0.1.6.post1) lib="";;
        0.1.6.post2) ;;
        0.1.7) lib="$lib:$d/ffi-early:$alt";;
        0.1.7.post2)
            lib="$lib:$d/ffi-mid:$alt"
            # These are dynamic dependencies of one wheel during lowering only.
            # The .cu still goes through the same NVCC, PTXAS and CUDA driver.
            export LD_LIBRARY_PATH="$d/runtime-13/nvidia/cu13/lib:$LD_LIBRARY_PATH";;
        0.1.7.post*|0.1.8) lib="$lib:$d/ffi-mid:$alt";;
        0.1.11) lib="$alt";;
        *) lib="$lib:$alt";;
    esac
    PYTHONPATH="$lib" nice -n 15 python -m experiments.pilot.releases \
        --out "$folder/$version.csv" > "$folder/$version.log" 2>&1 \
        || { tail -n 12 "$folder/$version.log"; return 1; }
    echo "OK $version"
}
export -f build_pilot_release
printf '%s\n' 0.1.6.post1 0.1.6.post2 0.1.7 0.1.7.post{1..3} 0.1.{8..16} \
    | xargs -P3 -n1 bash -c 'build_pilot_release "$0"'
python -m experiments.pilot.releases --merge --out "${PILOT_OUT:-experiments/pilot/results}"
