# How many nearby reversals can the experiment exclude?

Defined before the new sweep. This supplementary calculation complements
the primary pointwise rule. It uses the same family of simultaneous sign
limits in [the protocol](NEIGHBORS.md). It adds no data, timing
comparisons, eligibility changes, or tuning of either threshold.

A pair requires a printed gain of at least 1.10 on the **specific**
origin, a fresh gain and a fresh loss at the destination. For this
uncertainty calculation, a gain means that all four confirmation medians
of paired new/old ratios are strictly below 10/11. A loss requires all
four to be strictly above 1.20. Two parent references in two fresh
processes form the four comparisons. The secondary absolute floor adds
the condition that each corresponding median paired time difference
exceeds two microseconds. A time difference is not a ratio.

* Count a pair in the lower set only if all simultaneous upper bounds
  at the source establish a gain, and all simultaneous lower bounds
  at the destination establish a loss. Require valid and stable inputs
  as in the primary rule.
* Keep a pair in the outer set unless the published row misses the gain
  threshold, or its stable source has all lower bounds at least 10/11,
  or its stable destination has all upper bounds at most 1.20. With
  the absolute floor, all difference upper bounds at the destination
  at most two microseconds also suffice to rule out that pair. Requiring
  all four to exclude an endpoint is conservative. These outer sets may
  include impossible pairs. Invalid and unstable endpoints do not remove
  a pair unless the other endpoint or the printed row alone excludes it.
  An invalid measurement never supplies evidence of a speedup or loss.
* Take the union over candidate pairs within a change and count unique
  PRs at both ends. Unknown changes remain in the gap. Repeat for all
  edits, unit edits and their direction, shape and arity subsets, and for
  the other intervention menus. Do not add the resulting counts. Also
  count plain losses without requiring a gain on the origin.

This encloses the number of changes with such a pair among the exact
inputs tested, conditional on simultaneous interval coverage, validity
of the timers and checks, and the recorded printed ratios. It does not
cover out-of-domain inputs, untested sizes, new PRs, uncertain author
transcriptions or other machines. No independence across inputs or
between the references is required by a union bound. Within each
process the independent-block common-median assumption remains material.
The exact binomial tail calculation concerns the sign limits, not the
standard percentile intervals used for the primary report.
