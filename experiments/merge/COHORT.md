# Inference study • released workloads

Design written before A100 measurements of the new PRs. The older pilot,
public PR descriptions, code, and some published performance results were
visible. This is a local protocol, not an externally timestamped registration.

## Estimand and frame

Within the fixed [SWE-KERNEL-BENCH v0.1.1 release](https://github.com/IBM/swe-kernel-bench/tree/d3c2fb0179f9de8ab242b6b83eeb4da96a1797b1)
and the measured stack, how often is a change that looks acceptable on one
development workload reproducibly slower on another? The unit is a merged
PR, with one paired extraction kept per PR. We benchmark the extracted
operation. No claim is made that a maintainer ran our gate or shipped every
branch of a PR to every shape.

* Audit all 160 tasks in frame.csv. Exclude architectures above sm80, other
  interfaces, host comparisons, training/gradient tasks (including mixed
  forward/backward matrices), alternate variants and new functionality
  compared only to a reference or an alternate implementation. The two
  earlier incomplete pilot PRs stay recorded. Do not infer that a hand-written
  language implies a historical comparator. Read the source_baseline field,
  the wrapper, and PR. For example #415 is compared against a reference and
  #4104 against a different project's AWQ implementation. Treat both as
  alternates. Do include high-level old paths and pre-existing kernel
  compositions. Some have been reconstructed by the benchmark.
* merges.csv records upstream GitHub metadata. The head and base identify
  the PR. They do not establish byte identity of an extraction with Git,
  and merge does not establish which tests ran. The task data were already
  selected for performance on another device. Do not extrapolate prevalence.
* The 35 new PRs have a CUDA arm, including hybrid paths. Report separately
  from 17 reruns in the pilot's six-shape core and 8 previously tested short
  PRs. Retain each entire published workload list. A PR enters the primary
  analysis only with **all** workloads in all rounds valid. Show invalid
  comparisons separately. Never replace a failed case or change its size.
* Every row in workloads.csv includes its input parameters. Use the largest
  work proxy among rows matched to PR performance data, upstream benchmark
  grids or model configurations, falling back to the full list. Break ties in
  release order. Keep the pilot development choices on reruns. See design.py
  for exact correspondences. Table matches use reported dimensions, sometimes
  a product of batch and length. They need not match dtype, distribution,
  timer, device, all flags, or implementation revision. The documented set
  is the overlap we could identify with the released subset. For this subset
  also apply a multi-input gate (geometric mean of speedups >=1.10 and no
  median ratio >1.20 within the subset) then assess unseen rows. Treat all-
  documented lists as having no external coverage for this second analysis.

## Measurement and inference

* Prebuild native extensions for the board, report build separately. Use
  PyTorch 2.8.0+cu126, Triton 3.4.0, NVCC 12.8.93 on the A100. Set the SM
  clock to 1215 MHz. Memory clock target 1215 MHz, observe actual values.
  No counter collection. Use the direct old path including PyTorch, except
  for SGLang #20976 and vLLM #42527 where the previous path explicitly
  wrapped the operation in dynamic compilation. Use dynamic=True with the
  default backend there, also require agreement with eager. This is an
  approximation of the deployment stack. Never select a comparator by time.
* Three new processes per PR across separate passes. Development first,
  other inputs shuffled within process. Rebuild arguments with a fresh seed
  per block unless the published generator is deterministic. Independent
  storage via the upstream clone helper, randomize arm order, three warmups
  and 31 paired blocks. Touch a 256 MiB scratch tensor before each timed call
  and queue a short delay outside the interval. CUDA events include any
  GPU wait on host submission. Verify all output values in 10 blocks with
  the pinned benchmark checker. Split large tensor pairs only for verification,
  preserving the pair-level elementwise tolerance. Also record exactness.
* Screen on pass 0 only. Admit if median paired new/old <=1/1.10. A screening
  alarm is a median >1.20. A label needs the same held-out workload with the
  95% paired percentile-bootstrap lower endpoint >1.20 in both confirmation
  processes, 10,000 resamples per cell. Show development repeatability and
  absolute time as well. Pointwise intervals are conditional on the process.
  Report a stricter absolute floor of +2 microseconds and a simultaneous
  sensitivity using order statistics for small effects. Use PRs as units.
* Evaluate minimum, maximum, alternating extremes, boundary, path and
  uniform sampling without replacement at 1, 2, 3 and 5 extra inputs.
  'Boundary' prefers widths one off a power of two (>=7), then not divisible
  by 8, then powers of two. 'Path' visits new semantic strata first using
  the frozen flags, breaking ties by alternating extremes. They are source
  proxies, not dynamically traced branch IDs. Both reduce to size-based
  tie breaking when no specific dimension applies. Test the first alarm
  against independent labels, show whether the *same input* confirms, missed
  harmful PRs, false positives and measured expenses. Also replay 0.25, 1
  and 5 s per PR, charging started cases in full and counting late alarms
  separately. This uses order-dependent costs from the screen and excludes
  common initialization. A separate actual-order study will check replay.
* No unrestricted method claim on this cohort. Separate experiments use
  independently mined history, controlled interventions and real call sites.
  Do not add their selected or synthetic workloads to the PR denominator.

Source of task metadata and generators is IBM SWE-KERNEL-BENCH, with metadata
adapted under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
The [checker](https://github.com/IBM/swe-kernel-bench-harness/blob/347c8188ab124311ecf535f81c43a86533cde012/src/swe_kernel_bench_harness/bench_utils.py)
and task code remain at their upstream revisions.
