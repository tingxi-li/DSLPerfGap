#!/usr/bin/env bash
# One finite, serial pass. The default is read-only (print the plan).
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/env.sh"
if [[ " $* " != *" --run "* ]]; then
    exec python "$H100_TOOLS/run.py" "$@"
fi
test "$(realpath .)" = "$(realpath "$STUDY_RUN/source")"
test "$TORCH_CUDA_ARCH_LIST" = "9.0"
mkdir -p "$STUDY_RUN/logs" "$STUDY_RUN/state"
log="$STUDY_RUN/logs/queue-$(date -u +%Y%m%dT%H%M%S)-$$.log"
exec >> "$log" 2>&1
# Save the queue status before formatting the timestamp changes $?.
trap 'queue_status=$?; printf "%s exit %s\n" "$(date -u --iso-8601=seconds)" "$queue_status"' EXIT
echo "$(date -u --iso-8601=seconds) waiting for the measurement lock"
printf " %q" "$@"
echo
flock "$MERGE_CACHE/gpu0.lock" true
python "$H100_TOOLS/port.py" verify "$STUDY_RUN" --study source
export CUDA_VISIBLE_DEVICES=0
taskset -c 0-7 bash experiments/merge/locked.sh python -u "$H100_TOOLS/run.py" "$@"
