#!/usr/bin/env bash
# Usage: bash experiments/merge/locked.sh command [args ...]
# One visible device, index 0. Supply SM_MHZ & MEM_MHZ on a new board.
set -eu
exec 9>"${MERGE_CACHE:?}/gpu0.lock"
flock -n 9 || { echo 'Benchmark in progress' >&2; exit 1; }
info() { nvidia-smi -i 0 --query-gpu=name,clocks.gr,clocks.mem,clocks_event_reasons.active,power.draw,temperature.gpu --format=csv,noheader,nounits; }
test -z "$(nvidia-smi -i 0 --query-compute-apps=pid --format=csv,noheader)"
info
if [[ $(nvidia-smi -i 0 --query-gpu=name --format=csv,noheader) = NVIDIA\ A100-SXM4-40GB ]]; then
    : "${SM_MHZ:=1215}" "${MEM_MHZ:=1215}"
fi
: "${SM_MHZ:?}" "${MEM_MHZ:?}"
release_gpu_clocks() {
    sudo -n nvidia-smi -i 0 -rgc
    sudo -n nvidia-smi -i 0 -rmc
    info
}
trap release_gpu_clocks EXIT
sudo -n nvidia-smi -i 0 -lgc "$SM_MHZ"
sudo -n nvidia-smi -i 0 -lmc "$MEM_MHZ"
export SM_MHZ MEM_MHZ
info
"$@"
