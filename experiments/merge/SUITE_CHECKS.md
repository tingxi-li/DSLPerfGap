# N. Checks fixed after preflight, before timing

The 795-case numerical preflight passed. Two features of the correctness
inputs merit separate checks. Neither changes the registered inputs,
eligibility rule or candidate tests in [SUITE.md](SUITE.md).

* **Partial views.** The original I path proxy uses the visible width.
  Ten of the 60 BF16 CI cases in N (widths 33 and 1025 before taking the
  view) have a visible width divisible by four but keep a row stride
  that prevents vectorization. Preserve I's proxy. Show an additional
  stride-aware path order for RMS. For all cases publish the launch
  nodes, kernel names and the actual thread and unroll parameters in
  captured replay. Separate the predicted family from the exact launch.
* **Repeated values.** The TOP_K log has 156 distinct pairs of entries
  at the same dimensions and k with both ties flags present. The seeded
  permutations are shared. For 57 of the pairs, k is less than four, so
  the integer divisor is one. Check identical byte digests. For 99 the
  divisor exceeds one. Mark whether k separates items of equal value in
  the sorted input. Then the semantically correct result can have several
  different index sets. Do not count an ordering difference as an error.
  Test preservation of exact selected values, uniqueness and bounds.

Use the same estimand at each input as in the primary N study, the
median over 31 blockwise ratios of new to old duration. For the response
to repeated values, divide the estimated ratio with the ties flag by
the corresponding ratio without. Report multiplicative effects in
both directions above 1.20 and compare with the 57 negative controls.
In each confirmation process form a lower bound on this interaction
using the lower order statistic for the numerator and the upper order
statistic for the denominator. Use the reverse for the reciprocal.
Do not treat the 31 blocks in one input as paired in time with blocks
from the other input. Adjust the one-sided error level of 0.05 by
156 pairs × two timers × two confirmation processes × two inputs ×
two tails. Require the bound on the same direction to exceed 1.20 in
both processes. These bounds assume independent blocks within a process.
Correlated GPU observations can violate that assumption. The check
uses separate cells and captures with a common input permutation.
It cannot remove slow drift across cells or justify inference to other
projects. Report screening and both confirmation estimates even when
the adjusted test has low resolution.

Use equal weights on distinct cases in performance panels. For the
source order of additional queries, use first occurrence in the
correctness log, then the repository benchmark, then the held index
order. Restrict to each menu first. The order for the union is thus
sensitive to the CI suite size. The measured cost per query includes
setup and both timers in the new process. It does not include building,
CI queueing, checkout or previous testing on other hardware.
