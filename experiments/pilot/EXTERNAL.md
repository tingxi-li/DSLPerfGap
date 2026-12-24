# External workload experiment

Frozen before measuring the external pairs. This pilot uses the sources and
generators in [SWE-KERNEL-BENCH v0.1.1](https://github.com/IBM/swe-kernel-bench/tree/d3c2fb0179f9de8ab242b6b83eeb4da96a1797b1)
and the [upstream consistency check](https://github.com/IBM/swe-kernel-bench-harness/blob/347c8188ab124311ecf535f81c43a86533cde012/src/swe_kernel_bench_harness/bench_utils.py).
Metadata derived from IBM's benchmark is credited under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
No upstream implementation is redistributed. Prior published speedups were
visible during planning. No A100 test outcomes were used to define the sample.

* Use entries in manifest order, PyTorch or Triton to Triton, sm70/75/80+,
  at least six released full workloads. Use the first eligible variant of
  each PR. Select six evenly spaced indices including the endpoints before
  looking at timings. See exclusions.csv and matrix.csv. No re-selection
  after device failures. Incomplete or incorrect pairs are accounted for
  separately. All six cases must be valid for the primary analysis.
* For each PR define two dimensions, independent work items (rows, tokens,
  requests or groups as applicable) and work per item (span). The largest
  product is the development workload, breaking ties in release order.
  sample.py fixes this mapping for each PR. A task can vary dtype, mode and
  flags in addition to size. Identify these as workload changes. Do not infer
  causation from one dimension without a separate intervention.
* Use fresh seeds and randomized, interleaved pairs with independent argument
  storage, same inputs, 256 MiB cache preparation outside CUDA events. Check
  against the direct source on fresh inputs, including multi-outputs. For
  PyTorch sources also measure torch.compile(default), using it as baseline
  only if available and correct on the entire six-case matrix in all runs.
  Otherwise use the direct source for the entire PR. Also report all-direct
  sensitivity. These are remeasurements on this stack, not official scores.
  Autotuning inside a released implementation is part of that implementation.
* Screen once (run 0), then independently label with two fresh processes
  (runs 1 and 2). Median paired target/source <= 1/1.10 at development
  admits a change. Report admission repeatability. A harmful change has
  some other workload whose 95% paired bootstrap lower bound exceeds 1.20
  in BOTH label runs. Report worst confirmed ratio conservatively using the
  smaller of the two paired medians. The screening flag for a given extra
  test is its run 0 median > 1.20. Keep the development test separate.
* Compare development-only, minimum scale, uniform random, second largest
  and a preselected stress case with fewest parallel rows (break ties by
  largest span then manifest order). The last probes sensitivity of thread
  tiling to low parallelism. Also use the entire grid as a coverage reference.
  Compare one extra test each and retrospective budgets of 1, 5 and 30 s
  per admitted PR. Draw random orders uniformly without replacement.
  Use measured run 0 per-case elapsed cost including generation, checks,
  compilation, tuning and timing. Stop on an alarm or when the next case
  would exceed the budget. Report costs separately since JIT and disk caches
  depend on order. This is a replay with known costs, not a prospective
  scheduling guarantee. No charge for a common process start or offline
  analyst time. These tests cannot validate a policy for real forward calls.
