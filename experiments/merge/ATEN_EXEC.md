# K. Forward panels and dispatch testing

This is a separate prospective application of the A–J testing rules. The
[frame](ATEN.md), [workload grid](aten_grid.csv) and measurement protocol
are fixed before smoke and timing. The choices target the stated mechanisms.
This gives no frequency estimate for a service or for unsampled changes.
An excluded or inconclusive row remains in the ledger.

## Menus and assumptions

Each of eight pairs receives one anchor and 16 disjoint queries. The anchor
comes first in each process. Interleave the remaining panel rows, queries
and controls in a uniform shuffled order. Keep the anchor separate from
all other inputs when assessing the one-test gate. A second gate uses the
full deduplicated author panel or proxy panel against the same 16 queries.
Never combine source tiers silently. Assess the four changes with public
dimensions separately, the two with the author's explicit forward timers,
the ten printed vs 98 linked cases for #122970, and the repeated shape in
#107287 with and without occurrence weighting. Show all gains and losses
before conditioning, as well as a restriction to aligned queries only.

The [generator](aten_design.py) issues 1,223 unique within-change
configurations. There are 225 panel configurations including the eight
anchors, 128 costed queries and 870 additional controls. Direct evidence
and proxies are itemized in [the public examples](aten_examples.csv).
Manual controls follow actual source branches. The 16 queries in each
family probe both known transitions and common tensor shapes. The rankings
are the unchanged [extremes, boundary and path policies](design.py).
Element count orders min and max. Width is the number of elements reduced
in one row or group. Strata are the ordered pairs of predicted old and new
dispatch categories, computed before seeing launches or speed. They are
coarse classes, not an optimal selector. Path selection assumes a reviewer
can identify branches. Equal query counts exclude that human cost.

- **LayerNorm**. Two-pass vs vectorized paths use shape, precision and
  pointer divisibility conditions. At #107287 the new path can require
  aligned scale and bias. Expect the largest losses at widths divisible
  by four when one parameter starts at element 1. Negative controls
  include a shift of four, shifts of the input that disable vectorization
  on both sides, ineligible widths and the earlier PRs before this guard.
  Test all 100 distinct #107287 author configurations at four additional
  offsets. For all three PRs add a crossed panel of 32 or 4096 rows, widths
  1023–1025, eight layouts and nonconstant affine parameters.
- **GroupNorm**. Check one-spatial-element shape, the reduction switch
  around 512 elements per group, and the earlier spatial threshold of
  256. For controls cross two batches with two group counts and eleven
  spatial sizes holding the channel count fixed. The newer implementation
  changes the final elementwise path as well as the reduction, so a
  difference across thresholds alone cannot isolate either contribution.
- **Masked softmax**. Compare same-shape contiguous logical masks at three
  densities. A true mask entry is valid here, as encoded in that commit.
  Row width 513–1024 activates the changed guard. Predict a shorter launch
  sequence and little change below and above this range.
- **Softmax**. Probe either side of 1024, 2048, 9216 and 12256 plus
  nearby divisible widths, both aligned and with input offset one. For
  #122970 cross all linked examples with a one-element input offset.
  For #144679 shift the public issue's entire width window by 1024, testing
  whether the persistent transition has moved. Inspect the register-path
  exit at 9 × 1024 separately. The 48 KiB threshold uses the default
  shared memory allocation without opt-in on A100. Inspect the real launch
  symbols and geometry. These are not utilization or traffic counters.
- FP32 normal inputs drawn by a seeded device generator and cast to the
  test dtype. GroupNorm inputs instead use uniform [0,1), including
  public tensors of shapes (1024,512), (1024,512,7,7) and
  (1024,512,14,14). Unless specified, scale is one and bias zero.
  The nonconstant controls add independent Gaussian noise of sd 0.25 to
  both. Masks use 75%, 5% or all valid before forcing column zero valid.
  Use materialized, contiguous positive-stride views with an explicit
  offset into a larger allocation. Identical element counts alone are
  insufficient to assert data equality. Use equal seeds and require
  matching SHA-256 content digests of the corresponding inputs.

## Contract

Load every endpoint from a separately compiled and registered library.
For each input, check all three labels against an independent two-pass
FP64 population variance reference (epsilon 1e-5) or a max-shifted FP64
softmax. Verify the normalized tensor, returned means and reciprocal
standard deviations. Absolute and relative tolerances are (5e-5, 2e-4),
(0.002, 0.005), (0.01, 0.02) for FP32, FP16 and BF16 inputs respectively.
These are numerical acceptance tolerances for this experiment. Record
exact equality, finiteness, maximum absolute error, violations, and the
maximum fraction of allowed error, separately. Verify unchanged input
data and sentinels, finite reproducible outputs after graph capture
and after each timer, and exact agreement of the two old labels. Poison
captured outputs before replay. Direct output allocation is internal to
the adapter. A failing cell cannot count as a performance gain or loss.
A gate requires every selected case and every query to pass in all runs.

Use three fresh processes per change with different seeds. In each, randomize
timer order and shuffle old, duplicate old and new within 31 paired blocks.
Capture one complete call per graph. Direct timing submits the operator
through its PyTorch binding. CUDA events in both modes bracket the stream
work, with a 256 MiB scratch fill before each start event. The direct timer
can include delays submitting device work. Neither timer measures model
latency. Charge the actual first-process seconds for preparing, checking
and timing each configuration, excluding imports, library loading and
compilation. These costs depend on this harness and measurement order.

The primary timer is CUDA graph. Require a process-zero geometric mean
speedup of at least 1.10 and no individual case slower than 1.20 in a
development panel. A process-zero time ratio over 1.20 in a probe raises
an alarm. For confirmation use both later processes' paired median
intervals with 10,000 bootstrap draws over blocks. Slowdown requires
both lower limits above 1.20. Gain requires both upper limits below
1/1.10. Also show repeated admission and the conjunction of the ordinary
slowdown rule, absolute lower limits above 2 µs, A/A ratio between
1/1.05 and 1.05 or an absolute A/A median difference below 2 µs,
and a simultaneous one-sided rank bound over 1,223 × 2 timers × 2 held
processes. This bound assumes independent blocks conditional on process.
Use [the unchanged budget replay](policies.py) with exact random
expectations for finite query counts and the first-alarm stopping rule.
Always report actual denominators. A single corpus is inadequate evidence
for a new testing technique. Do not pool the additional controls into
the primary query denominator.
