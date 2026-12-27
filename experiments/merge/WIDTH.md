# Does measuring more cases help if the decision uses an average?

This is a **post hoc** analysis of [retention](RETENTION.md). We have
seen the underlying measurements, full-list aggregates and a preliminary
calculation of the split between unselected and selected losses on
subsets. No inputs, A100 timing, PRs or confirmation labels are added.
The [original budget exercise](BUDGET_PORTABILITY.md) uses first-alarm
stopping. Here the question is about what to do with measurements
*after all paid tests have run*. All compared checks are hypothetical.

## Fixed review set and three ways to miss

Keep the 39 admitted I–M PRs with the same 16 held rows each. Do not
fold the development case into the average. For each k from 1 through
16 give every subset of k distinct held rows equal mass within PR. Both
checks see the same first-process costs, compared to the original old
copy. Complete every selected test, regardless of any early warning.
Time is not equalized across k. For a fixed subset both checks have
identical timings and test counts. The two confirmation processes over
the full list still determine which PRs have a loss.

* Mean. Pass if the geometric mean speedup of the k ratios is at least
  1.10. Use exact integer products of the measured binary64 paired median
  new/old ratios and compare with (10/11)^k. This avoids ranking by a
  rounded displayed mean. Ignore differences in input frequency or cost.
* Guarded mean. Additionally require no selected row with a measured
  new/old ratio above 1.20. Also report this upper limit alone.
* Among harmful PRs still passing a rule, count three disjoint events.
  No confirmed row was selected. Some were selected but none of those
  triggered the 1.20 warning in process zero. At least one selected row
  itself warned and confirmed, yet the rule let the change pass. A
  warning at a different input cannot count for that last event.
  Report the number of PRs with **no** confirmed row that a check would
  reject. These are rejections relative to this endpoint. Some such PRs
  genuinely provide too little average gain. They are not proven safe.
* Check the same split using the simultaneous ratio criterion and the
  criterion requiring both parent copies from RETENTION. These change
  only the reference labels. No screen or eligibility is re-tuned. Show
  the nine common public passes and individual project groups separately.
  The projects, panels and confirmation definitions overlap.
* Save integer counts for every k and PR. When increasing k by one in
  the same random permutation, count transitions that go from rejection
  to acceptance or vice versa. In particular, count restored passes
  where the prefix already included a confirmed row that warned. There
  are C(16,k) × (16−k) equally likely prefix/extension pairs per PR.
  Conditional rates on rare events are not needed. Save the input
  indices for every singleton-to-pair restoration with such a warning.

## Could a different speed threshold do just as well?

For each k fix **one global cutoff** on the geometric mean of the same
tested rows. Allow even thresholds lower than 1.10 and randomized
mixtures of cutoffs, including accepting everything or nothing. Give
this comparator the confirmation outcomes in advance to choose its
best cutoff distribution. It may not change the cutoff after observing
which subset, operator or PR it sees. The threshold budget is the
expected number of rejections among PRs without a confirmed loss for
the comparator under study. Measure the largest expected number of
harmful PRs rejected without exceeding this budget, as in [the earlier
threshold comparison](FRONTIER.md).

For fixed k the expected counts have common denominator C(16,k). Pool
all PR/subset pairs as integer weights and sort the k-fold ratio products
using a common power-of-two denominator. Ties cannot be split. Sweep from
higher costs to lower, including the two extremes. With mixtures the
attainable pairs lie in the convex hull of these cutoff points. Its
upper boundary at the chosen cap is an optimistic bound for any such
threshold. Keep the integer endpoints and exact mixing fraction. Also
give the best nonrandomized count. The bound is evaluated on the 39
admissions only. It does not cover rules which inspect individual rows,
other input selection schemes, adaptive thresholds or times from other
devices. It is a within-list comparison, with no generalization test.

Counts are exact expectations over a finite choice of tests. Subsets
overlap, and multiple inputs are attached to the same change. No tests of
population significance, extra independent studies or estimates of the
frequency of future regressions follow from the number of subsets.
