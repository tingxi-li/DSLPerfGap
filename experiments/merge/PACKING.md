# O2 · Nonempty rows within blocks and across grid-stride iterations

Explanatory follow-up to [O](SNAP.md) on PyTorch #43354. In O's first
pass, 1,048,576 rows with a fixed total of 4,194,304 repeats and run length
64 gave new/old ratios near 0.70 and 1.73 for contiguous and periodic
nonempty rows. Those assignments change the number of active blocks.
Here control the total within every 512-row slice. The above data and the
first L measurements were visible before defining this follow-up. This
adds no PR and does not change any primary outcome.

## Factorial design

Use the same unmodified old and new binaries as L. Both have a grid of
2,048 blocks of 512 threads for exactly 2^20 rows. The original code
assigns one thread per row. Each warp spans 32 rows once. The new code
assigns a warp per row, with 32 grid-stride iterations per launched warp.
Hold mean output per row m and reciprocal active fraction d fixed within
each comparison. Use every pair m in 1, 2, 4, 8, 16 and d in 2, 4, 8, 16,
32, plus a placebo m=4 and d=1 with four identical count vectors. The
motivating pair is m=4 and d=16. In every 512-row slice, 512/d rows get
h=m*d repeats and the rest get zero. There are four schedules.

* Pack the active rows into one interval at the start of the slice or
  interleave one active row in every d. This changes how many warps
  reach a store in the original kernel.
* Keep this pattern fixed or rotate it at each new grid-stride step.
  Advance packed rows by 512/d positions and interleaved rows by one,
  wrapping to the first position after d steps. The set of warps with
  stores over the whole lifetime of the new kernel changes. The number
  of active old warps stays fixed at the given packing level.

Check vector digests, row counts, full sorted multisets and exact output
size per slice. Verify the same theoretical counts from the assignment
formula independently. Record total and maximum write-loop iterations
per warp and how many warps and blocks can issue any output. These are
static properties of the assigned rows. There is no measurement of
resident warps, transactions or device counters. Changing the pattern
also changes where threads write in memory. Static counts alone cannot
explain the timing.

## Execution and interpretation

Three fresh processes, randomized case order. Within each of 31 blocks
permute the four patterns and, within each, old, duplicate old and new.
Use the same captured graphs across patterns, same input, prefix and
output addresses and the same unmodified grid. Copy values and prefix,
reset output and touch 256 MiB before each timed event pair. Time the
single captured kernel. Verify exact output against a CPU construction
and both guards for every pattern, before and after. Check inputs.

Give the four ratios and paired absolute changes. For each binary, compare
interleaved to packed at each rotation setting and compare rotated to fixed
at each packing setting. Also give the analogous ratios of latency ratios
and the multiplicative interaction across all four corners. Use within-block
contrasts with paired sign bounds. In both confirmation processes require
the interval to lie above 1.20 for harm or below 1/1.10 for improvement.
Include a 2 µs floor for the primary new/old comparisons, duplicate-old
controls and a simultaneous sensitivity covering all 104 such comparisons
in both confirmation passes and both tails. Label an opposite outcome
only when both directions confirm. Report the placebo and all 25 pairs
regardless of the motivating cell. No independence across cells assumed.
