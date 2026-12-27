# Dividing the same test budget between two workload lists

This secondary comparison was specified during the last confirmation
pass of [the single-parameter study](NEIGHBORS.md), after seeing the
original holdout results and before examining perturbation outcomes.
The earlier study proposed and measured the tests. This analysis adds no
GPU measurements, strategies selected by timing, or new PRs.

## Fixed scope

All 9 and 8 original [published admissions](AUGMENT.md), reported
separately. The two panels share neither PRs nor repositories. Retain
their primary clock and conditioning. Each change has two disjoint lists.

* **Held** contains the 16 fixed supplemental tests of the original study,
  IDs 1 through 16. The original workload designs differ between PRs.
* **Edited** contains only the 2,271 single-parameter tests that had no
  matching prior descriptor in the original local grid, at least 27 per
  PR. Omit 9 edited tests coinciding with the held list and 4 matching
  other earlier tests. Keep an audit of those 13 omissions. The two
  lists are disjoint in descriptors, not necessarily in execution paths.

Use the same rules on the old and new measurements. Re-read the original
31 paired blocks with the new decimal-tick interpretation, both references
and both confirmation processes. An alarm is a valid first-process median
new/old ratio above 1.20. Require both duplicate-reference checks (ratio
within a factor of 1.05 or absolute time difference under 2 µs), valid
measurements in all passes and all four rank-11 lower bounds above 1.20
to confirm a slowdown. The relative and absolute sensitivity requires
the four rank-11 time differences also above 2 µs. A family sensitivity
uses rank 3 for relative loss in both lists. A family of (2,455+272)
inputs × two modes × two confirmations × two controls × two tails ×
two measures still allows rank 3 under a one-sided sign tail with total
error 0.05. No new interpretation of time-series independence. These
decisions leave the historical one-reference findings unchanged and
make changes induced by harmonization visible.

## Finite-list calculation

Primary count budget 16, the size of the original list. Also 2, 4 and 8.
Compare all held, half held with half edited, and all edited. Each change
gets its own budget, one vote and an independent random order. Draw
uniformly without replacement inside each designated list and shuffle
the chosen tests together uniformly. Give every test a position even
when it fails validation. No timing data are used to choose inputs.
Report the following quantities for each PR and panel.

1. **Coverage** is the probability of sampling a confirmed slowdown
   under complete information. This uses the entire budget even if
   another input would have generated an alarm first.
2. **Location** is the probability that the first alarm is itself
   confirmed. Charge every test through this first alarm or the end
   of the list. This is the primary decision endpoint. Show also all
   alarms, alarms without confirmation at that input, and expected
   test counts. The fixed denominator includes every PR even when
   neither list exposed a slowdown.
3. Calculate expected counts of distinct PRs. Within PR, the chance of
   no loss is the product of the two hypergeometric zero probabilities.
   Condition on the number of alarmed draws from each list. The first
   one is uniformly distributed over the drawn alarms. Given a total
   of a>0 alarms among b chosen inputs, its expected position is
   (b+1)/(a+1). Convolve independent PR decisions to report the full
   distribution of coverage and locations. These are exact randomization
   distributions on observed lists, not confidence intervals about other
   changes, workload distributions or GPU measurements.

Retain results broken down by PR. In particular, identify both gains and
losses in opportunity when switching lists. This study holds the **cap on
inputs** fixed. Shapes, run dates, input draws and preparation times can
differ. It cannot isolate a causal effect of an edit operator, equalize
wall time or recommend replacing a developer's particular tests without
examining their purpose. [The measured orders](AUTHOR_ORDERS.md) address
costs separately.
