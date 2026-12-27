#!/usr/bin/env bash
# Run under bash experiments/merge/locked.sh from the repository root.
set -eu
test "$SM_MHZ" = 1215
test "$MEM_MHZ" = 1215
phase=${1:?choose smoke or time}
shift
if [ "$#" -eq 0 ]; then
    set -- ferrum luminal locus scx ggml goai flash sgl ort tona foundry
fi
dest=${TRANSFER_RAW:-experiments/transfer/results/raw}
case "$phase" in
    smoke) rounds=3 ;;
    time) rounds="0 1 2" ;;
    *) exit 2 ;;
esac
failed=0
for r in $rounds; do
    for key in "$@"; do
        if ! python -m experiments.transfer.suite "$key" "$r" --out "$dest"; then
            echo "Failed $key $r" >&2
            failed=1
            if [ "$phase" = time ]; then exit 1; fi
        fi
    done
done
exit "$failed"
