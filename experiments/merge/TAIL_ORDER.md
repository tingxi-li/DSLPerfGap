# Can unselected values reverse a TopK speedup?

A controlled follow-up to the [path coverage audit](PATH_COVERAGE.md).
We know the historical measurements and the audit of synthetic
workloads. In Paddle #40941 two of three observed tests within one
observed launch class showed robust losses. The third did not alarm.
Paddle #78321 has a different unconfirmed representative. This motivated
a test stricter than grouping by recorded graph nodes. Keep all arguments,
addresses, input and output shapes, value histogram and expected output
bytes fixed. Vary the order of values that never appear in the answer.
The study is conditional on one A100 and its recorded toolchain. No new
independent PRs or assumptions on workload prevalence enter the audit.

## Menus

Use every TopK edit in the [two-repository frame](FRAMEWORKS.md), including
changes not admitted under the original gate. Use the original historical
binaries, each against its own parent. Use FP32, largest values, sorted
output and one row at widths 8,192, 32,768, 131,072 and 262,144. Test
k of 1, 2, 4, 5, 8, 16, 20, 32, 33, 50, 64, 128 and 256. Keep the
existing restriction k > 1 on #78409. OneFlow #10009 returns indices.
Paddle #30403 uses the transpose required by its historical axis. Source
trees and ancestry overlap. Individual test conditions are not PRs.

For #40941 only, fill in every missing integer from 1 to 64, keeping
larger k above, and add two rows on the original 13 k values as a
control. For two rows the one-row radix path is not chosen in either
build. Do not pool the additional tests with the common PR menu. Check
sorted k=32 and width 32,768 as the preselected example of a possible
context miss. Also check k=1 and k=8 at the same width. Show counts over
the whole grid, including unresolved cases and negative controls.

## Contents and intervention

Use 1 through n exactly representable in FP32. A block of 1,024
consecutive positions has its own consecutive ranks. Each of its
four groups of 256 has its own consecutive ranks, independently
permuted with a reproducible seed. Keep the last 1,024 positions entirely
fixed. All answers use only the last 256. Independently verify values
and positions. Reuse the same vectors across k and source pairs.

Reorder the preceding blocks as a whole. Keep the movements at multiples
of 1,024, so each subsequence of positions with the same index modulo
1,024 has the very same values, and all 1,024 consecutive values move
together. Compare ascending blocks, descending blocks, a random
permutation and the lower half ascending followed by the rest descending.
No permutation alters the final block. Check that they all differ.
Use independent seeds for the three timing processes and a fourth seed
for the full untimed commissioning pass.

The historical KeMatrixTopK parent of #40941 scans every 256th element
per thread and initially maintains a list of length min(k,5). Track the
number of successful insertions implied by the source in its first scan.
All winners are on distinct threads, so no thread needs to exhaust five
winning positions. The logic is checked on the actual input layout and
the observed 256-thread parent. This calculation is a source prediction,
not a runtime counter. The specific prediction is more successful
insertions and a longer parent time on ascending blocks. The one-row
change uses RadixTopK and a sort. No prediction of invariance is assumed.
Changing data order can also change other costs. The experiment identifies
an order effect, not the exclusive contribution of the insertion loop.

## Timing and checks

Use precisely one captured CUDA graph per version per condition. Every
order reuses that same graph instance, the same output, workspace and
input addresses. A device-to-device copy outside timing puts the required
values in that same input buffer. For a single graph, write 256 MiB after
the input copy. For a repeated graph, replay that same version and input
after the copy. Then time a single replay. Keep all stream operations in
order. Record the contents and expected output hashes, launches, order,
event times, telemetry and image of the implementation manifest. Check
the two parent allocations, input, sentinels, raw scores where applicable,
and exact index sequence on direct calls and replay before timing.
Repeat the checks for each value order after each timing condition.
Any failure excludes all order comparisons for that configuration.

Use 31 matched blocks with all four orderings of both historical sides
and of the parent duplicate randomly interleaved. Treat process zero
as screen only. Require both remaining processes and both parent
denominators to independently put the paired interval for new/old above
1.20 (loss) or below 1/1.10 (gain). Within each order check parent
duplicate medians for agreement within a factor of 1.05 or below 2
microseconds of drift. Require the two opposite conclusions on a fixed
configuration for a reversal. Compare the rising order to falling,
random and partial orders on the same matched block, for the parent,
its duplicate, the change and the two ratios of new/parent time.
Report interval envelopes, the change in absolute times, and whether
the ratio of ratios lies entirely inside (1/1.10,1.10) or beyond one
of those bounds. Report thresholds independently of any direct time
ratio between permutations. Check all conclusions with a conservative
simultaneous order bound. Allocate .05 over 572 configurations, two
schedules, two confirmations and both tails of at most 23 paired
contrasts per condition (4 × 2 within, 3 × 5 across). Treat trial
blocks as exchangeable within each process for this check. No population
inference. Report the confirmatory medians and all raw data.
