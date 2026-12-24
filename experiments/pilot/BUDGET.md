# Paying for tests in the order they execute

This is an order and cost sensitivity study, specified after the original
six-workload results. The primary policy replay used one measurement order,
charged the same cost for a given input in every simulated ordering, and knew
which test would go over budget. Here we execute the actual sequences with
isolated compiler cache directories. We keep the 24 admissions, per-PR
comparators and harmful labels from the primary six-workload analysis,
regardless of remeasurement. A developer could know the incumbent, but
our preferred comparator used the complete original matrix. No additional
workloads contribute labels, and this is not independent policy validation.

1. Run the three fixed orders from EXTERNAL.md and three distinct uniform
   random permutations of the five tests per PR. Fix schedule.csv before
   timing. The random draws are illustrations, not exact expectations.
   Randomize the order of the 144 (PR, order) pairs. Use a pair of new
   processes, first with fresh local Triton, Inductor, PyTorch kernel and
   CUDA cache directories, then with those files present. This does not
   flush the OS page cache or make the driver or filesystem cold. Keep the
   same seed, input and interleaving within a workload across all arms.
2. Time development first, then run the entire sequence regardless of
   outcomes. Keep the original 21 paired blocks and 10 checks. Generate
   only the comparator and target, plus eager for correctness if the
   comparator is compiled. No fallback for an unavailable comparator.
   Include input generation, warmup, compilation, measurement, validation
   and per-test cleanup in the wall-clock interval. Development is a
   shared initial step, reported separately. Exclude process creation,
   imports, compilation wrapper construction and the initial CUDA setup.
3. Read each trace in order without consulting future costs. At 1, 5 and
   30 seconds per admitted PR, launch a test only while time remains.
   Stop after the first alarm (median paired time ratio >1.20), invalid
   comparison or exhausted budget. A test is not preemptible. Count only
   results delivered by the deadline in the primary column. Also report
   alarms available on finishing the last started test, total time charged
   including overruns, and PRs over budget. One additional test without
   a deadline is a separate control. Later measurements are never charged
   against an earlier prefix. A full trace is retained so that the same
   actual order can support all budgets. Reused directories contain the
   entire first trace, analogous to a repeat CI run.
4. Count a flag on a harmful PR separately from a flag on its specific
   confirmed workload. Unavailable results are inconclusive, never clean
   passes. Separate false alarms on other PRs from misses. Verify the
   development gate again but do not re-select. Do not interpret time
   changes as effects solely of JIT reuse. The repeat always runs second.
