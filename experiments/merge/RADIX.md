# Timing the correctness inputs of CCCL #12763

A purposive external case after cohorts A–F. One new merged PR. We inspected
first-parent titles under cub/cub, then PRs for sorting, top-k and reductions.
We selected [#12763](https://github.com/NVIDIA/cccl/pull/12763) for an explicit
SM80 change with numerical A100 before/after tables and successful relevant
functional test jobs. Its favorable data and dispatch source were visible.
The design below precedes timing on this stack. This is a stress test of
the implied decision, outside the earlier denominators. It is a general
CUDA primitive with no assumption about frequency in a model.

## Evidence

* [A100 key-only table](https://github.com/NVIDIA/cccl/pull/12763#issuecomment-7097351859)
  and [key-value table](https://github.com/NVIDIA/cccl/pull/12763#issuecomment-7097366372).
  Preserve IDs, line numbers, hashes, dimensions, classifications and derived
  ratios. The focal subset is **all signed keys with 8 or 16 bits**, the two
  widths whose policy changed. All 208 such rows had a favorable classification.
  Status for all 488 A100 rows is also available, including ambiguous outcomes.
  The project compares robust intervals, different from our gate.
* [CI summary](https://github.com/NVIDIA/cccl/pull/12763#issuecomment-7102515693)
  and [Actions run](https://github.com/NVIDIA/cccl/actions/runs/45151859883).
  Job results are for head 00fbdafb. The bot counts 212, the Actions jobs
  endpoint has 229 entries (224 successful, 5 skipped). Different counting
  rules are possible. Extract the non-build CUB job subset and check the
  CTest lines. The [RTX A6000 host job](https://github.com/NVIDIA/cccl/actions/runs/45151859883/job/137664260321)
  is one of seven jobs with explicit success for key widths 8 and 16.
  Job names alone do not prove execution of a specific seed or call.
  Neither a mandatory performance gate nor A100 functional CI is asserted.
* The PR's stated benchmark base f5f3aedc is the parent of 00fbdafb.
  Use them for the primary contrast. Also compare first parent 038a3601
  against merge 9c6a2e9c on all interventions. Each pair differs in a single
  [policy file](https://github.com/NVIDIA/cccl/blob/9c6a2e9cab491f4a9dfb8fa39b3fcc355b4dced6/cub/cub/device/dispatch/tuning/tuning_radix_sort.cuh#L2009-L2090).
  17 libcu++ headers differ between these two bases. CUB, Thrust headers and
  the relevant benchmarks are identical across bases. Keep compiler, flags
  and hardware fixed. No sweeping of compiler versions.

## Benchmark bridge

* Every affected combination of signed key width, value width (none, 8, 16,
  32, 64 and 128 bits), offset width (32 or 64), N from 2^16 through 2^28
  in four exponent steps and [key entropy](https://github.com/NVIDIA/cccl/blob/00fbdafb98550d9218848be90c358aaf7f17153d/nvbench_helper/nvbench_helper/nvbench_helper.cu#L350-L404).
  As in [keys](https://github.com/NVIDIA/cccl/blob/00fbdafb98550d9218848be90c358aaf7f17153d/cub/benchmarks/bench/radix_sort/keys.cu)
  and [pairs](https://github.com/NVIDIA/cccl/blob/00fbdafb98550d9218848be90c358aaf7f17153d/cub/benchmarks/bench/radix_sort/pairs.cu)
  the bit range is the full key, ascending, and the output is separate.
  Use uniform random bits, bitwise AND of 3 draws at entropy 0.544 or
  5 draws at 0.201. PyTorch supplies random bits. CUB's own NVBench
  generator transforms floating draws. Hold values fixed across arms, use
  caller-provided temporary storage and the same CUDA events as other
  local experiments. This is a dimension and distribution-family match.
  No identity claim about inputs, allocator, board, clock or timer.
* Developer-table decision uses all 208 direct comparisons in process 0.
  Require validity everywhere, >=1.10 geometric mean speedup and no row
  with median new/old >1.20. Preserve two further passes and every row,
  independent of whether the gate repeats. Compare centers with PR values.
  Report the same rule on the PR table and the small-grid subset separately.
  Tests are conditioned on measured arrays, one fresh array per process.

## Functional test transfer

* Build the upstream [bit-window test](https://github.com/NVIDIA/cccl/blob/00fbdafb98550d9218848be90c358aaf7f17153d/cub/test/catch2_test_device_radix_sort_keys.cu#L114-L162)
  from each side of the PR using its original fixture, types, Cartesian
  generators, reference, assertions, host launcher, CUDA RNG and the
  project's [Catch2 pin](https://github.com/NVIDIA/cccl/blob/00fbdafb98550d9218848be90c358aaf7f17153d/cmake/CCCLGetDependencies.cmake#L28-L31).
  Compile the test in isolation with TEST_KEY_BITS of 8 and 16 and
  TEST_LAUNCH=0. Instrument one [temporary byte offset](https://github.com/NVIDIA/cccl/blob/00fbdafb98550d9218848be90c358aaf7f17153d/cub/test/catch2_test_launch_helper.h#L227-L260)
  and export the exact signed inputs and reference **after** their original
  assertion. Use one fixed nonzero Catch2 seed per process, matching both
  checkouts. Compare complete captured payloads, preserve hashes, and check
  against a second stable-sort implementation. No published CI seed is known.
* Replay the actual inputs, offset, direction, N and bit interval outside
  the test. For each key width there are 4 empty windows (copy controls)
  and 5 proper nonempty windows from {0, floor(k/3), floor(3k/4), k}, in
  both directions. The test draws N from [131072,262144]. Across processes
  the intervention unit is the same width, direction and interval on a fresh
  draw of that test. Also test a full-key sort on each identical input,
  holding everything but the requested bits constant. A ratio on the new
  implementation alone is insufficient to establish a regression.
* Preselect the first low-digit interval, [0,2) ascending I8, for a
  one-extra-input decision and its I16 counterpart [0,5) for a second
  probe. The [old dispatcher](https://github.com/NVIDIA/cccl/blob/f5f3aedcd4c898359b677b27618be48e90004177/cub/cub/device/dispatch/dispatch_radix_sort.cuh)
  needs only one digit there. Compare the prespecified order with the earlier
  count-budget baselines on the entire signed test including empty intervals.
  Use pass 0 for selection, stop on first alarm, require confirmation on the
  same functional case in processes 1 and 2. This is one illustrative PR.
  The label is never inferred from the selection. Timing cost replays charge
  paired blocks and A/A time. Show actual tests and setup separately.

## Mechanism and checks

* With caller-allocated scratch, 32-bit offsets, ascending order and random
  signed keys, test key-only and 32-bit values. Hold the entire input fixed
  as end_bit takes every value from 1 through the key width, begin_bit=0.
  Add a 32-bit key control with unchanged policy. N is one below, exactly at
  and one above the single-tile threshold obtained from the C++ dispatcher,
  also 8192, 65536, 196608, 1048576 and 16777216. Compare new/old around
  the old digit width (5 or 7), the new digit width (8) and the tile handoff.
  Keep matched public rows as controls in this panel. The
  [single-tile path](https://github.com/NVIDIA/cccl/blob/00fbdafb98550d9218848be90c358aaf7f17153d/cub/cub/device/dispatch/dispatch_radix_sort.cuh#L1111-L1157)
  remains. The multi-pass and onesweep paths incur different fixed work.
  Predict a comparatively worse change for narrow bit windows above the tile
  boundary. Record actual graph nodes, launch parameters and available kernel
  names. No reliance on performance counters.
* Use exact output checks against stable ordering of the masked, sign-adjusted
  keys and permutation of all value bytes. NumPy stable CPU argsort through
  1,048,576 items and torch.sort(stable=True) above that, where the latter
  may use a related CUB implementation. For all functional replays require
  agreement with the original C2H reference too. Check for input changes and
  keep failed results. Reuse one shared scratch allocation within each row
  for sequential stream calls, separate outputs for distinct revisions.
  A/A repeats the old path. Validate before and after timing.
* Primary direct, evicted preparation. On functional and controlled cases
  also replay CUDA graphs with identical preparation. 31 paired randomized
  blocks in each of three fresh processes. Use the COHORT.md label rule,
  also test +2 us, a 1.05 or 2 us A/A guard, a simultaneous order statistic
  over all 36 functional cases and both confirmation processes, and agreement
  across both revision pairs. Confidence intervals condition on one process.
  For the full factorial report all outcomes without counting changes.
