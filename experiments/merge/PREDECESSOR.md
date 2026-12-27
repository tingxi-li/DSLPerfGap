# T · Is an old/old/new control neutral?

Targeted follow-up on the first screen of LMDeploy #3465. This is a
timing-protocol sensitivity study under fixed software. The primary
labels, anchor choices and budgets remain unchanged. We saw K and most
of the first K–M model screens, plus process zero in L, M, Q and M2a.
Among the 1, 63 and 64 token queries in the original M screen, old and
its duplicate followed old or new 103 and 82 times respectively, after
dropping the first interval per query. Their conditional median costs
were about 21.5 and 28.7 µs. The seven-arm M2a screen showed fewer
immediately repeated old implementations and a different overall ratio.
Several properties differed. Test previous implementation experimentally.

## Fixed comparison set

Take all 391 original anchor and query configurations of all 23 changes
in K, L and M, with the same input draw in each of the three independent
processes. These are the changes in [the earlier chain study](CHAIN.md).
They share the input and capture adapters. Temporally separate workloads
do not act as new PRs. Report the motivating example and other PRs
separately. Neither this discovery example nor those used to design
earlier intervention grids are prospective validation of a testing method.

Build six separate single-call graphs per input. Use the original old and
new, a second capture of each, and two untimed predecessors. No child
graphs or modified kernel configurations. The previous call uses the same
data as the measured target. Check graph launches and the exact tested
inputs against K–M. Check every capture and every forced transition
before and after timing against the same numerical or semantic reference.
Keep input copies and guards. Reset mutable inputs and outputs, including
in-place triangles, before *every* sweep. This applies to both predecessor
and timed target. Output graphs may have their own buffers. Captures and
their input and output addresses are fixed throughout the comparison.

## Schedule

Randomize the order of configurations, captures and the four schedules.
Use 31 blocks in each schedule. Record the exact block orders and raw
durations. Per schedule, warm every involved graph and enqueue a short
GPU sleep before event blocks. Keep data preparation, the buffer write
and predecessor replay outside the measured interval. Use a 256 MiB
write before every invocation. Measure one graph launch at a time.

1. Old duplicate. Permute old, old duplicate and new within each block,
   matching the three roles in the original graphs.
2. New duplicate. Swap old and new labels in that same ordering,
   including the duplicate. The pair of primary labels, capture handles
   and data stay fixed.
3. Pair only. One independent random permutation of old and new per
   block. There is no third invocation.
4. Assigned predecessor. In each block permute the two predecessor
   conditions. Within each, independently permute both old and both
   new targets. Immediately before each timed target replay an independent
   old or new graph, followed by the same reset and buffer write as all
   other conditions. Thus every target sees both predecessors in every
   block. Performing all visits to each previous implementation in the
   same block also limits exposure to long-term time drift.

The schedule comparison tests the entire change in composition and order.
The last experiment changes the prior call while holding the target and
its immediate preparation fixed. No claim of full cache eviction or
specific hardware cause. A predecessor effect can include differences
in previous activity, resource use, code state, memory traffic or
scheduling. Do not generalize to latency in an unrelated serving stack.

## Estimation

For the direct effect on each target compute signed paired differences
and ratios with *previous new / previous old* in each block. For the
strict test use exact simultaneous two-sided rank bounds on both ratio
and difference medians in both confirmation processes, for all 391 × 4
targets. Require the lower bound above 1.10 or upper below 1/1.10 on
both copies of the same implementation in both processes in the same
direction. Separately require both absolute intervals wholly above 2 µs
or below −2 µs. Display both natural and assigned sequences. Observed
predecessor strata in natural sequences pool duplicate and primary by
implementation, omit the first position and have unequal sizes. Those
strata only describe association.

Compare the change in ratio new/old under all schedules, retaining the
original comparison and both reruns with a duplicate. In the assigned
condition compare the primary targets after old, after new, after
themselves, and after each other. Also take the per-block sum of each
target's two durations divided by two, an equal mixture of predecessors.
The labels on this last comparison apply to the specific mixture. They
are not a new reference truth. The conditional comparisons have a full
second old/new control. Use both duplicates to check stability whenever
available. Assess the ratio change from old-duplicate to new-duplicate
and from self to opposite with separate simultaneous bounds as above.
The natural schedules have distinct blocks and are not paired in time.
Propagate each schedule's own rank bounds, taking the more conservative
limit from the two later processes.

Retain the original screen on process 0, confirmation on 1 and 2, gain
criterion (both upper endpoints below 1/1.10) and loss (both lower
endpoints above 1.20). Report PR counts first holding admission fixed to
the original K–M decision. Then recompute it per regime and show every
loss, admission change and both the relative and additional 2 µs criteria.
Primary cell-level quantities include all valid cells, with anchors
marked. At PR level count only held losses and never replace a failed
original gate with a new one in the fixed-admission analysis. No new
test choice is made from these results.
