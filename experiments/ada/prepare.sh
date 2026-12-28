#!/usr/bin/env bash
# Provision an independent measurement copy. Nothing here sets clocks.
set -euo pipefail
: "${ADA_ROOT:?Set ADA_ROOT to an absolute workspace outside the archive}"
: "${CUDA_HOME:?Choose the CUDA 12.8.1 installation}"
[[ "$ADA_ROOT" == /* && "$CUDA_HOME" == /* ]] || { echo "Use absolute paths" >&2; exit 2; }
cd "$ADA_ROOT/source"
grep -q 'experiments.ada.guard' experiments/merge/locked.sh || {
    echo "Missing the staged SM89 launcher" >&2
    exit 1
}
export MERGE_DATA="$ADA_ROOT/data" PILOT_DATA="$ADA_ROOT/assets"
export CUDA_VISIBLE_DEVICES=""
action="${1:?Expected toolkit, install, sources, assets, build, rebuild or check}"
if [[ "$action" == toolkit ]]; then
    # Optional user-local toolkit assembled from NVIDIA's 12.8.1 redistributables.
    # Never overlay an existing system or local toolkit.
    [[ "$CUDA_HOME" == "$ADA_ROOT/cuda-12.8" && ! -e "$CUDA_HOME" ]]
    mkdir -p "$ADA_ROOT/downloads"
    out="$(mktemp -d "$ADA_ROOT/toolkit.XXXXXXXX")"
    while read -r digest rel; do
        file="$ADA_ROOT/downloads/${rel##*/}"
        if [[ ! -f "$file" ]]; then
            curl -fSL --retry 3 "https://developer.download.nvidia.com/compute/cuda/redist/$rel" -o "$file.part"
            mv "$file.part" "$file"
        fi
        echo "$digest  $file" | sha256sum -c -
        tar -xJf "$file" --strip-components=1 -C "$out"
    done < experiments/ada/cuda-12.8.1.sha256
    ln -s lib "$out/lib64"
    "$out/bin/nvcc" --version | grep 'V12.8.93'
    mv "$out" "$CUDA_HOME"
    exit 0
fi
: "${VIRTUAL_ENV:?Activate a private Python 3.12.3 virtual environment}"
if [[ "$action" == install ]]; then
    bash experiments/merge/install.sh
    python -m pip install --no-deps cmake==3.31.6
    python -m pip install --target "$ADA_ROOT/tlgen" --only-binary=:all: --no-deps \
        tilelang==0.1.12 apache-tvm-ffi==0.1.11 z3-solver==4.15.4.0 \
        torch-c-dlpack-ext==0.1.5 ml-dtypes==0.5.3
    exit 0
fi
source experiments/ada/env.sh
python -m experiments.merge.prepare check
case "$action" in
    sources)
        python -m experiments.merge.prepare sources
        python -m experiments.merge.prepare verify-sources
        python -m experiments.ada.lineage --fetch
        python -m experiments.transfer.upstream --fetch
        ;;
    assets)
        # Retain the original order, omitting assets exclusive to paused studies.
        python - <<'PY'
from experiments.merge.prepare import MODELS, child
for name in MODELS:
    if name in ("merge.moe_assets", "merge.w8_assets", "merge.w8_data", "merge.unflagged_assets"):
        continue
    opts = ["--fetch"] if name in ("merge.coat_assets", "merge.bags_graphs") else []
    child("-m", "experiments." + name, *opts)
PY
        ;;
    build)
        python -m experiments.ada.builds full --jobs "${BUILD_JOBS:-2}" --run
        (
            unset CPATH
            PYTHONPATH="$ADA_ROOT/tlgen:$PWD" python -m experiments.transfer.build
            export TRANSFER_CACHE="$ADA_ROOT/transfer-clean"
            mkdir -p "$TRANSFER_CACHE"
            cp -a "$ADA_ROOT/transfer/upstream" "$TRANSFER_CACHE/"
            PYTHONPATH="$ADA_ROOT/tlgen:$PWD" python -m experiments.transfer.build
        )
        ;;
    rebuild)
        # Stage two new source trees before running this action.
        for group in core matched; do
            (
                cd "$ADA_ROOT/source-$group"
                export MERGE_CACHE="$ADA_ROOT/clean-$group/cache"
                source experiments/merge/env.sh
                python -m experiments.ada.builds "$group" --jobs "${BUILD_JOBS:-2}" --run
            )
        done
        python -m experiments.merge.clean_code --clean "$ADA_ROOT/clean-core/cache"
        python -m experiments.merge.clean_extended --clean "$ADA_ROOT/clean-core/cache"
        python -m experiments.merge.mapping_rebuild --clean-cache "$ADA_ROOT/clean-matched/cache" \
            --clean-results "$ADA_ROOT/source-matched/experiments/merge/results" \
            --dest experiments/merge/results
        python -m experiments.ada.lineage --build
        ;;
    check)
        python -m experiments.merge.prepare verify-sources
        python -c 'from experiments.merge import review_fix_source, decode_history_source; review_fix_source.check(); decode_history_source.check()'
        python -c 'from experiments.ada.dispatch import warper_inputs; from experiments.merge.warper_design import KEYS; warper_inputs(KEYS)'
        python -m experiments.ada.host --record
        python -m experiments.ada.replay
        ;;
    *)
        echo "Unknown preparation action $action" >&2
        exit 2
        ;;
esac
