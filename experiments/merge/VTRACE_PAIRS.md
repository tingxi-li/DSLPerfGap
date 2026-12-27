# Paired sensitivity to replacing activations

An additional analysis of [the classifier replay](VTRACE.md). The
design already pairs the real and artificial arms within each block.
The contrast below was added after commissioning and the first two
timing processes of the first round, before either confirmation round.
It is exploratory. No measurements are selected using magnitudes or
directions. Keep every planned comparison, including failed pairs.

For the first occurrence of each recorded shape compare real data
with the fixed synthetic generator. Analyze each PR, shape, batch,
precision and schedule separately. Do not mix different weights or
sites. Recheck input and parameter hashes. Each arm within a block
uses its own aligned allocation. Inputs, outputs and address alignment
are checked. Exact virtual addresses are not matched across inputs.
The timing contrast measures substitution under this protocol. It
cannot rule out an address effect. A separate [TopK test](TAIL_ORDER.md)
reuses a single graph and address on all permutations.

For each block take the real/synthetic latency ratio on the parent, old
duplicate and merge. Take (new real / old real) / (new synthetic / old
synthetic) and its old-duplicate analog within that same block. Analyze
medians of ratios, without dividing two marginal interval endpoints.
Keep status, shift and interval for every paired comparison. Require
both duplicate checks within a factor 1.05 or under 2 microseconds
for the parent on each input. Analyze both confirmation processes and
both denominators separately. Use 1/1.10 and 1.10 as lower and upper
margins, as in the index distribution experiments. Require *all*
intervals completely within the band to count as bounded. Count an
increase or decrease only if all intervals clear the same outer bound.
Repeat at 1.05 and 1.20. Unresolved, invalid and unstable pairs are
separate categories.

Use the same 31-block paired interval, and separately simultaneous
order bounds over 2,496 pairs, two schedules, five comparisons per
pair, two confirmations and two tails. Distinguish a loss of performance
on the change from a shift in the relative effect of that change.
Precision, PR and workload counts are reported separately. No claim of
independence across PRs, sites, batch sizes, devices or paired results.
