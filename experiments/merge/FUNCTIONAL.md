# Could existing functional tests expose the cost?

Exploratory follow-up after seeing two reduction alarms and a related
negative comparison. Reuse the projects' data generators and parameter
products for ordinary nonempty tensors with no axis or a single axis.
The purpose is to separate selecting a test, checking its output and
comparing it with the parent revision on the same input.

* The [ANY job](https://github.com/flagos-ai/FlagGems/actions/runs/51293010118/job/158449030144)
  reports the marker any, with 24 selected and passed. The
  [ALL job](https://github.com/flagos-ai/FlagGems/actions/runs/51292493418/job/158447385853)
  reports all, 359 selected and 24 passed. See functional_jobs.csv for the
  two log slices, total skips including collection skips, and the three
  checked Git blobs per test merge. All six equal those in the final
  revisions. The jobs used marker selection in
  [test-op.sh](https://github.com/flagos-ai/FlagGems/blob/cf7f57a453a7c0187b9939a2824d209cc9b1c1b3/tools/test-op.sh#L325-L357).
  No inference about tests executed in any other job, or about timings
  elsewhere. These are functional tests and there is a separate kernel
  check described in FIELD.md.
* On the [ANY](https://github.com/flagos-ai/FlagGems/blob/cf7f57a453a7c0187b9939a2824d209cc9b1c1b3/tests/test_any.py)
  and [ALL](https://github.com/flagos-ai/FlagGems/blob/1f8c32e03fc67d7d7a666ecdf55579637d6dd93a/tests/test_all.py)
  trees, the generic tests named test_any and test_all use scalar reduction
  and each has 24 full configurations. test_any_dim and test_all_dim have
  different pytest marks and respectively 144 and 96 full configurations.
  Omit multi-axis entry points and tests for other accelerators. Reuse
  normal (Bernoulli 1/2), all true and all false patterns where specified,
  both keepdim flags where used. Include the corresponding quick-mode
  products separately (28, 20). One draw per random test and run.
* [Argmax](https://github.com/flagos-ai/FlagGems/blob/e175f2331047980e7d79bab04c771adf0603ec54/tests/test_reduction_ops.py#L92-L129)
  has no linked job here. Take the 54 full and four quick nonempty tests
  with Gaussian values and ordinary dtype rounding including possible ties.
  Invoke the same direct operator without ATen interception. No argmax
  uniqueness repair. For all three PRs require exact agreement in dtype,
  shape and values with the PyTorch result. Retain failed cells.
* Match the two graph regimes of REDUCTIONS.md with an independent parent
  capture as A/A, 31 randomized blocks, three fresh processes. Screen
  alarms from run zero. Require all numerical checks and both other
  processes' lower 95% paired median bounds above 1.20. Also report cases
  passing A/A (within factor 1.05 or absolute gap below 2 microseconds in
  both confirmations) and with paired median cost at least 2 microseconds
  in both. Add a conservative one-sided order-statistic check across the
  394 inputs, two preparations and two confirmations. Count cells and
  report excesses per PR and entry. Cases differing in keepdim may exercise
  the same kernel. These are coverage counts, never independent PR samples.
* The grids were transcribed from source and checked against the listed
  Git blob IDs. Recreating their inputs on one A100 does not replicate
  the CI machine, its random draws or its software environment.
