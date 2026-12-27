# D2 · From a review comment to a measured intervention on the same branch

This is a within-PR follow-up for [SGLang #47410](https://github.com/sgl-project/sglang/pull/47410).
Do not increment any sample count or alter any earlier decision. The
A100 measurements in D, the [public discussion](TIMELINE.md), the
[concern](https://github.com/sgl-project/sglang/pull/47410#discussion_r4597677057)
and [reply](https://github.com/sgl-project/sglang/pull/47410#discussion_r4598586728),
and the earlier LMDeploy split experiments motivated this choice.
The submitter reported 0.42–0.83× speed at batch 1–4 on MI350X with 256
available splits. We have no raw timings for that comparison. We test
the same proposed mechanism using an A100, this machine's split limit
and the same pinned stack throughout. The other GPU is not a replication.

## Historical contrasts

Use the actual intermediate revisions fetched from the PR head. Select
the upstream parent brought in at the last merge before both corrections,
the state immediately before the first correction, and the two successive
corrective commits. Name these base, draft, grid and fixed. Compare the
loaded grouped path at base and fixed with the PR landing's parent and
postimage, respectively. Record digests of the full files as well as the
matching part of the module. Unrelated changes outside the matched code
remain out of scope.

* draft versus base is the net effect of the draft.
* grid versus draft changes only the stage-one launch policy for this path.
* fixed versus grid changes the stage-two early stop for ordinary decode,
  retaining the short loop for deterministic decode.
* fixed versus base checks whether the result has returned to parity,
  improved or remained slower. Time a duplicate base call as a control.

This analysis treats the reported losses as hypotheses. The controlled
effects are from the historical implementations, not a reconstruction of
the reviewers' traces. No counters or changes of compiler are involved.

## Workloads

Use BF16, page size 1, a single query token, one head tile for MLA
(16 query heads, 1 shared KV head, width 576 with a 512-wide latent
value view over the same cache). Use even lengths 1,024, 4,096, 16,384
and batches 1, 2, 3, 4 and 8. Check and report the actual scheduler
output per request. Ordinary mode uses the historical scheduling kernel
with a cap based on SM count and a maximum context of 131,072. Run the
same inputs using the deterministic schedule with 256 tokens per split.
Add the original deterministic grouped-query development shape from D
at batch 64, 64/8 heads of width 64 and 4,096 tokens with a 512-split
cap. Together these yield 31 settings. This is a shape study on controlled
inputs at the operator interface, without end-to-end server overhead.

Keep Q, K, V, indices, metadata, intermediate buffers and output addresses
fixed across arms and replay all launches of one call as a unit. Generate
one seeded set of requests per length, selecting prefixes of the batch
for the smaller settings. Pair modes on the same data. Compare with a
dense FP32 reference excluding TF32. Check absolute and relative
tolerance 0.02 for BF16, finite outputs and reproducibility on replay.
Report exact numerical differences separately, even inside tolerance.
The attention score scale is fixed across arms. Do not time invalid
comparisons. Repeat with identical inputs in three fresh processes, varying
the ordering of settings and the independently shuffled arm orders.

## Decisions

Time the full two launches and each of the two stages in separate warm
CUDA graphs with 16 calls, measuring 31 shuffled paired blocks. The stage
breakout is diagnostic, with separate graph submission and cache state.
Keep the full replay as the primary outcome. Check active blocks using actual
launch grids captured off-clock, and distinguish the grid extent from
logical splits with work. A shorter launch alone cannot establish a
timing penalty.

As in D, use the first process for a point estimate and the other two
for confirmation. A confirmed loss requires each lower limit on the
new/old time ratio to exceed 1.20. A confirmed improvement requires each
upper limit to be below 1/1.10. Also report the stricter subset above
2 µs of added time and whether the confirmation intervals lie entirely
in [1/1.05, 1.05]. Compare to both base copies for the overall draft and
fixed decisions. Never interpret a failed loss test as equivalence.
A recovered setting has a confirmed draft loss and an upper bound for
fixed/base no higher than 1.20 against both copies. Report a near-parity
subset and observed regressions of duplicates. Keep within-process
intervals separate and condition claims on this device and menu.
