# Holding the TopK input fixed and changing two launch choices

A follow-up to [the excluded-value test](TAIL_ORDER.md) on Paddle
[#45312](https://github.com/PaddlePaddle/Paddle/pull/45312). In a repeated
graph five inputs changed from confirmed gain to confirmed loss after
a permutation of losing elements. These are known examples. No new PR
enters either frame. This change did not pass the primary development
gate. It combined a new block reduction and other loop edits with two
specialization changes. For all of our rows the previous build used
256 threads and a candidate list capacity of 5 per thread. The changed
build varies both. More than one intervention might remove a reversal.

## Fixed comparisons

Repeat the four widths and FP32 largest-sorted single-row setup, retain
all five known cells, and add controls. For every width test k = 1 through
9, 25, 32 and 64. These k values choose capacities 1 and 5 in the
historical merge. Include ascending and descending blocks of 1,024 with
the final block fixed. Use previously unseen within-group permutations for
each run, including a separate untimed check. These are constructed
scores. For every setup the multiset, final selected values, indices and
subsequences as multisets per residue modulo 1,024 are held fixed.
Compare single and immediately repeated replay separately.

Preserve the three native graphs including a parent duplicate as in the
previous test. Use the merged operator itself at six valid donor shapes
to locate its six existing kernel instantiations. Use the actual device
function from that graph to launch each of 64, 256, 512 threads crossed
with list capacities 1 and 5. Use the native target argument vector and
stream throughout each comparison, including the destination and source
addresses. The function and matching block width are the only changes.
No recompilation, driver clock change, transfer to another compiler or
hardware counters. Collect graph node names and launch dimensions and
check them against the six known C++ instantiations. Require all six to
be distinct. A direct call of the specialization selected by the changed
build is a check against the native historical launch. Old and merged
graphs retain separate output buffers. Require exact FP32 results and
int64 index sequences, unmodified inputs and intact guards on all nine
arms, all orders, before and after timing. Report failures and exclude
the entire affected condition.

## Outcomes

For each schedule compare the merged and six alternative launches with
both parents. Use the 31 matched blocks, two confirmation processes, A/A
stability and thresholds in TAIL_ORDER. Keep the same implementation
and address during a permutation. Require the historical merge and the
direct call to the identical specialization to agree within 1.05x or
below 2 microseconds of drift at the medians. Require the duplicate
parent to pass that check too. Interleave all 18 combinations per block.
Check that the original 5 reversals persist at native launch on the new
vectors. At the same inputs report whether a reversal remains if we set
only the block width back to 256, only the capacity to 5, or both, while
keeping the rest of the new code. If a native parameter already equals
the old value, that comparison is an identity. Also report direct ratios
of the native specialization to each of these three alternatives and
ratios of the ascending/descending effects between alternatives. Record
the direct capacity and block interactions in a 2 by 2 crossing of
native and old choices where both differ. Compare against a 1.10x change
in either direction and report uncertainty, including the case of all
intervals within (1/1.10,1.10).

Use medians of paired block ratios. Report both ordinary paired bounds
(ranks 11 and 21) and a familywise sensitivity from the binomial rank
method assuming independent blocks. Divide 0.05 over 48 settings, two
schedules, two confirmations, two tails, 28 version comparisons (seven
arms, two orders, two parents), nine direct comparisons (three rollbacks
crossed with two orders plus three order interactions), and up to
three factorial interactions (two orders and one order interaction).
This analysis isolates block width and capacity in the compiled merge.
The remaining gap to the parent can reflect other simultaneous changes.
No attribution to a specific instruction or a counter value is made.
