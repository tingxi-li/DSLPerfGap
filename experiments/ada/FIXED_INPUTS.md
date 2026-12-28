# Holding tensor bytes fixed for PyTorch and LMDeploy

This is a post hoc sensitivity analysis. The primary comparison always uses the
original input builder on each device. The additional comparison covers the
eight K and eight M histories, for which the archive identifies the input tensors
of each invocation by digest. It changes input preparation only. It does not
alter a timed kernel, a numerical threshold or eligibility in the primary study.

## Why the seed is insufficient

The contiguous CUDA distribution kernel in PyTorch 2.8 assigns a Philox
subsequence to a thread. The mapping from output indices to threads depends
on the launch size. The maximum for these 256-thread blocks is 108 × 8 = 864
on A100 and 142 × 6 = 852 on this board. Different strides also change the
offset for later calls on the same generator. See
`aten/src/ATen/native/cuda/DistributionTemplates.h` in the pinned PyTorch build.
This observation concerns the input generator. The kernels under study
run with their own device-specific launch rules.

## What the runner does

1. Extract the original per-row input digests for each of the three seeds.
   Only digests, keys and seeds are used for tensor reconstruction.
2. Call the installed PyTorch random operators on the original device, dtype
   and generator. Small draws retain the native launch. For a larger contiguous
   draw, capture the single distribution node on a side stream. Check the
   kernel name, 852-block grid, block size and shared bytes. Before instantiation,
   set the grid to `min(864, ceil(n / 256))`. Require that this is the only
   change in observed launch metadata. Replay, synchronize and advance the
   generator offset by four times `ceil(n / (4 × blocks × 256))`.
3. Release that graph before returning the tensor. The normal benchmark code
   sets up the real graph for timing. The device properties, RNG implementation,
   kernels, validations and the measured CUDA graphs retain their actual identity.
4. Require the full first input set to match in a separate preflight. Require
   every input digest to match its respective A100 trial before measuring that
   row in each run. Retain the original row and arm orders. Report failures in
   the hardware and numerical checks as usual. Hash agreement does not confer
   eligibility.
5. Recompute the primary analysis in a temporary view, replacing only K/M
   with the additional logs. Compare per-input labels on the common eligible
   A100-admitted histories. Timings in the two Ada runs come from different
   processes. A difference is not by itself the causal effect of the tensors.

## Superseded input generator

An initial implementation used a small cuRAND kernel with the same intended
stride. It failed five of the first twelve preflights and one later input check.
In particular, the first input of #38557 row 59 and #70271 row 67 had incorrect
FP32 digests. Their original digests were recovered with PyTorch's actual
distribution kernel. The entire prototype batch, including successful checks
and timings, was removed from the analysis before running the replacement
across all sixteen PRs. The original source, logs, console output and traces
are in [the prototype archive](results/history/fixture-before-native/).
The [ledger](results/tables/fixture_history.csv) links each attempt to the new
session. No original measurement in K or M was replaced.

See [the generator](fixture.py), [the independent check](fixture_report.py),
[the alignment table](results/tables/fixture_alignment.csv) and
[paired held-out observations](results/tables/fixture_inputs.csv).

