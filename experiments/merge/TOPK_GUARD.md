# Why did a previously timed neighbor fail a later forward check?

## Scope

This audit was designed **after** observing rejected forward calls on
the two-test schedule of [Paddle #40941](https://github.com/PaddlePaddle/Paddle/pull/40941).
The issue arose on the [revised width](NEIGHBORS_PREFLIGHT.md), accepted
by the replay guard. The earlier width 5,001 never executed. This is an
audit of numerical comparability on the tested path. Keep this separate
from the performance findings and retain every original decision,
including test costs for invalid cases. Do not time a corrected input
in place of an invalid one.

## Hypothesis from the source

Use the same [parent](https://github.com/PaddlePaddle/Paddle/blob/d951f3afb250a7937415c774f1e5ce7739783d96/paddle/fluid/operators/top_k_function_cuda.h)
and [landing](https://github.com/PaddlePaddle/Paddle/commit/45078d9fdba53561a38027820d72625904615051)
as the rest of the study, with their historical bindings, and FP32,
one sorted row of width 6,667 and k = 5,000. See [framework
extraction](framework_paddle.py) and [untied values](framework_data.py).
These are isolated extracted functions, with the CUDA and PyTorch
environment of the study. This audit makes no claim about current
Paddle versions or any production service.

The parent uses 256 threads with local lists of five. Each thread owns
columns with one remainder modulo 256. It refills its list when a round
of block selection ends, with the consumed entries removed. The condition
on the **value** of the last slot of the list can inhibit future refills
when that entry equals minus one. A valid input can have that value.
In the generated order it has zero-based rank 3,334. Hypothesize that
a premature stop in this one thread suppresses its smaller values.
In a CPU model, consume globally ranked elements until some thread
supplies five in the current round. Test at the start and after every
round through the sentinel whether it is fifth among the remaining
entries for its own thread. Predict the full sorted order with that
thread's lower ranks omitted when this happens. Account for the case
where all omissions fall beyond k. Test the prediction element by
element. The landing takes a different path for this one-row case.

## Intervention and controls fixed before the audit

Use one untimed A100 process and the original parent, a duplicate
invocation of the parent, and the landing. Reconstruct seven earlier
draw slots (three full sweeps, the corrected preflight and three
public-first orders). Check the stored prefix digest and counts of
unequal values and indices, including all coinciding policy trials.
Generate 64 further permutations with the original formula in the next
64 slots. This test fixes all sizes, input allocation within a draw,
rank and correct index set. Every relevant value is exactly representable
in FP32. For each permutation use a random order of three calls per arm.

* Unmodified unique integer values from 3,333 through minus 3,333.
* Replace only minus one by minus 1.25. No tie or order change.
* Placebo. Replace only minus two by minus 2.25, leaving minus one.

Check the full value and index output against the known ordering in
each variant. Save the input permutation, all returned indices and
every discrepancy between a returned value and the element it names.
Check input integrity and guard regions. Compare the original and
placebo error masks and compare the CPU prediction with the full
parent output. Report mismatches to the hypothesis. Use the 64 new
cases solely for this check. They neither enlarge the PR denominator
nor estimate the frequency under any deployment distribution.
