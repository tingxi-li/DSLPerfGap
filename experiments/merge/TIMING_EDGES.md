# Timing thresholds and decimal equality

This is an analysis correction, after collection. It changes no kernels, timing
blocks, thresholds, reference arms, or workloads. It applies to the 40-change
extension, the paired vision controls and the follow-up probes.

## Which side counts

* A development speedup of at least 1.10× includes equality. For a single
  point this means changed time divided by old time is at most 10/11.
* A confirmation requiring a lower bound above 1.20 or an upper bound below
  10/11 excludes equality. A paired effect strictly inside a factor of 1.10
  also excludes equality at either endpoint. Touching the boundary is
  unresolved, even in a stable comparison.
* The digits are those written by the logger. Integer conversion here does
  not increase clock precision. For example 10.240 divided by 11.264 is
  exactly 10/11 in decimal arithmetic. Dividing their binary floating point
  approximations gives 0.9090909090909092.

## Scope and impact on the A100

| Population | What changed |
| --- | --- |
| Framework development gate | A direct call for Paddle #29404 exactly meets 1.10× in all three sessions. The secondary direct pass count rises from 18 to 19, with no additional confirmed loss. The primary graph gate stays at 22 of 37 with 8 affected. |
| Vision feature versus control | Of 14,976 contrasts over both schedules and all targets, 625 ordinary and 824 simultaneous 10% interval labels move from inside to unresolved. No changes at the 5% or 20% thresholds. |
| Swin penalty comparisons | Of 14,112 contrasts, 339 ordinary and 612 simultaneous labels move from inside to unresolved. No directional effect or test hit changes. |

These interval counts refer to two analyses of the same rows. Do not add
them. Performance testing decisions for the 174-change sample are unchanged.

The framework reader resolves near-equality of the selection median by the
exact ratio of the decimal values. The paired analyses use integer units of
the last recorded decimal place and do the final division after multiplying
the terms of the ratio. The rank, specialization and final numerator probes
also round the ratio only once. The independent readers reconstruct these
values directly from the raw logs, with a separate arithmetic implementation.

Recheck with `python -m unittest experiments.merge.test_timing_edges`,
`python3 -I -S experiments/merge/check_framework.py` and
`python3 -I -S experiments/merge/check_consumers.py`.
