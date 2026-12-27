# What switches when a public example changes by one?

This is a follow-up on **both** historical optimizations with a confirmed
unit reversal in [the 17-change perturbation study](NEIGHBORS.md).
It was designed after reading those outcomes. The same two PRs cannot
supply independent evidence about other PRs. The earlier [TopK
intervention](TOPK_SWITCH.md) tested changes in the ordering of losing
values and two launch choices. This experiment addresses a different
transition, from selecting 10 scores to selecting 9, on ordinary
permuted scores. Retain the original panel and admission labels.

## Predictions on held widths

The [schedule](unit_dispatch_grid.csv) separates observed examples,
unmeasured widths and additional contrasts. Before measuring this study
check that no width in the prediction group occurs on the same PR in
either framework_grid.csv or neighbors_grid.csv. Shapes were selected
near known examples. These are conditional predictions, after discovery,
with deliberately constructed controls.

* [Paddle #45312](https://github.com/PaddlePaddle/Paddle/pull/45312)
  selects the candidate list capacity per thread as k divided by five
  with integer truncation, clipped to 1 through 5. At each of 266240,
  288768, 323584 and 348160 columns, predict a confirmed gain at k=10
  and a confirmed loss at k=9. Evaluate rows 1 and 10 separately, giving
  eight pairs. Replay the same permutation of distinct FP32 scores with
  k=8, 9, 10 and 11. Within k, compare against the same sorted scores
  and indices, including ties in neither inputs nor outputs.
* [Paddle #77098](https://github.com/PaddlePaddle/Paddle/pull/77098)
  can use eight BF16 elements per vector when rows do not exceed 1024,
  width is at least 32 times the rows, width is divisible by eight
  and the three data pointers are 16-byte aligned. Vector width four
  is another legal path. Otherwise a row-moment reduction and a separate
  application run. At 1024 rows, predict an aligned gain at each of
  49152, 57344, 73728 and 90112 columns and a loss one column to the
  right. Report one fewer and four more columns as controls. Repeat the
  three original 1024-row centers, vary rows and include narrower sizes.
  The same seed does not guarantee identical arrays across widths.

For the seen group repeat all eight original unit reversals. On the new
widths use only the specified direction for the four RMSNorm predictions.
Keep the other side of the boundary separate. Count successes out of
all eight and four predictions, respectively, plus whether they survive
simultaneous bounds. Retain controls and misses. No independence claim
between pairs. A length change can alter output semantics.

A complete mechanism match requires replication, and an intervention
build that agrees closely with the historical merge on both inputs.
For TopK also require a loss with forced capacity one at k=10 and a
gain with capacity two at k=9. For RMSNorm require a loss for both
forced fallback and the one-element scale offset on the center, with
those two agreeing closely. Count the components separately too.

## Holding arguments and memory addresses fixed

A host-only [build](unit_dispatch_build.py) keeps the complete historical
device code. Verify the host text differs and **every** executable SM80
section in the intervention is byte-for-byte identical to that of the
historical merge with the same symbol and size. Rebuild with the pinned
flags and original sources. Keep both untouched historical libraries.
Capture separately the historical parent, duplicate parent, untouched
merge, intervention in its default state, and each forced state. Use the
same input, scale, outputs, auxiliary storage and stream. No repacking,
extra arithmetic or padding in the measured interval. Capture actual
launch names and grids. Use the duplicate parent and the default
intervention as negative controls.

* TopK holds the requested k fixed. In the host dispatch only, force
  capacity 1, 2 or 5. At k=9 test whether capacity 2 restores a
  confirmed gain against the parent. At k=10 test whether capacity 1
  makes the merge regress. Keep the observed block size and every other
  launch choice. Test both directions on the same example pair.
* RMSNorm uses the default, disables just the width-eight choice, or
  disables both vector choices. Never enable an illegal vector path.
  On the aligned center, test whether disabling both reproduces a
  confirmed loss against the parent. Also shift the BF16 scale pointer
  by four elements or one element on separate storage containing the
  same bytes, with no arithmetic change. This physical control uses the
  untouched merge. Check that it takes the same path and gives the same
  result as the corresponding forced version. It does not exclude an
  independent effect of moving the address. All relative comparisons
  to the parent use the aligned parent.

Build FP64 references for RMSNorm with epsilon 1e−5 and BF16 scales.
Use the [framework tolerances](framework_data.py) on every output and
row statistic. TopK output IDs and scores must be exact. Check unmodified
inputs, guards, poisoned outputs and bitwise equality of values between
same-path runs. Preflight all cases without timing. Keep validation logs
and any failures. A mismatch stops the preflight. Failures during timed
passes are reported and cannot establish a result.

## Measurement and analysis

Run process 0 for a repeat of the first measurement, and 1 and 2 for
confirmation, each with a new input draw and random case order per PR.
Use 31 randomized interleaved CUDA event blocks per case and schedule.
One replay after writing 256 MiB before each arm is primary. Compare one
immediate repeat separately. No cache state or hardware counters are
assumed. Record hardware and fixed software. No model input is altered.

Apply the same confirmation rule as in the single-argument study.
Retain the widest interval between the 11th and 21st ordered paired
new/old ratios in both confirmation processes against both references.
Check that the duplicate/old paired median time ratio is within a
factor of 1.05 or the absolute value of the median paired time difference
is under 2 microseconds in each confirmation.
For direct comparisons between controls use the named denominator.
Require a lower bound above 1.20 for a loss, upper below 1/1.10 for a
gain, and both strictly between 1/1.10 and 1.10 for close agreement. Preserve
inconclusive results. Check the extra 2 µs floor independently. Use the
median of the two confirmation point estimates against the named first
reference for display. The sensitivity takes ranks 3 and 29 with total
sign error budget 0.05 over 128 inputs, two schedules, at most nine
contrasts per input, two controls, two runs, two tails and two measures,
conditional on independent blocks. No inference to unobserved PRs.
