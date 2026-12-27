# Can adding a counterexample change the result of an averaged benchmark?

A secondary analysis after seeing individual workload results, the
[aggregation study](RETENTION.md), the [menu study](WIDTH.md) and
[published evidence](FW_EVIDENCE.md). All measurements and outcomes
are archival. No added PRs, new GPU trials or claim about upstream
projects' CI. We previously studied a decision computed **only** over
the supplemental tests. Here the original panel stays in the score.
This models a maintainer adding a row to an existing benchmark and
continuing to report its geometric mean.

## Fixed inclusion

Use the nine public and local panel admissions in [I–M](REVIEW_EVIDENCE.md)
and separately the eight in [the two further repositories](FRAMEWORK_EXEC.md).
Retain the published panel mapping even when the original baseline
was different. A paired panel must have geometric mean speedup at least
1.10, with no individual new/old time over 1.20, both in the published
numbers (every reported device, where applicable) and in local process
zero. One vote per distinct mapped workload for the local gate. Keep
the original study's timing mode. Repeat on panels where each example
also meets 1.10 in both sources. Report this subset separately. Do not
make precision, site or revision equivalence claims from a match.
No averaging of numbers from different platforms. All augmented
scores use local measurements only.

## Strongest possible challenge within the menu

Let r be the within-process median of the new/old time ratio across
31 matched blocks. For an original panel P, form P plus k additional
distinct rows from that PR's disjoint held menu H of 16. Give each
row equal weight. Let the score be one over the geometric mean of r.
Reject below 1.10. Also consider requiring every r at most 1.20.
This per-row check is evaluated on the same measurements and charged
for the same number of rows. No early stopping.

For a fixed k the smallest possible score uses the k largest r in H.
This follows by exchanging a smaller selected ratio for a larger
excluded one. Take the smallest score over all k from 1 through 16.
This is deliberately favourable to the tester. It is a bound, not
an achievable prospective rule. A pass at this minimum means that
**no selection** of distinct supplemental tests from this menu could
reject by the mean. It does not cover repeat weighting, changed tests,
future runs or other averages. Compute with integer products of
binary64 ratios against (10/11) to the appropriate power. Keep ties
and preserve integer row IDs. Separately report the largest single
slowdown the panel could admit, the worst single addition, adding
the confirmed regressions alone, and all 16. The confirmed-only set
is an outcome-dependent diagnostic.

Enumerate all nonempty subsets in the first process. Check the
ordering argument by enumeration. For each exact size report expected
rejections by the mean, the per-input cap, and both checks for a
uniform subset in each PR. Count subsets containing an alarm which
later confirms on the same input but is averaged away. Save the
corresponding supplemental-only result on identical rows. Include
PRs without a confirmed loss to assess unsupported rejections.
No independent workload sampling or population model is assumed.

## Confirmation sensitivity

Preserve the ordinary loss criterion on H. Each confirmation process
must have the 11th of 31 old-to-new paired cost ratios above 1.20.
Apply the panel calculation separately in both confirmations with
both old copies. For simultaneous bounds allocate 0.05 to 137 + 90
mapped examples plus (16 + 11) × 16 held inputs across the original
panel candidates, two tails, two confirmations and both references.
This includes panels not admitted. The 4th and 28th order statistics
cover the process medians under the independent sign model for timing
blocks. Correlated timing, quantization, past selection and drift are
limitations. No across-PR independence is needed for a union bound.

For each process and reference take the upper endpoint on every
original input and the k largest upper endpoints among additional
inputs. The resulting speed is a lower bound for **every** selection
of k inputs on the simultaneous event. Check even k=0 in the final
statement of sustained average gain. Require the smallest of all
these bounds to be at least 1.10. For a simultaneous counterexample,
require the same held input's lower endpoints to exceed 1.20 in
both processes and against both references. Report each property
and their intersection. A failed bound is inconclusive. This procedure
does not count all possible subsets as independent observations.
