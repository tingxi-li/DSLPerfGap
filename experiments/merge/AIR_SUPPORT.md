# Support sensitivity for the original Git probability experiment

This is a post hoc interpretation of AIR.md after seeing the 144 settings
and 51 slowdowns. Keep the measurements and the original tolerance gate,
including failed checks. Require old and new to pass their original tests
in all three processes. For the two Git launchers only, add one sensitivity
at a time to this subset.

* For every row require the same index of the maximum. A change does not
  establish a generated-token change under a stochastic sampler.
* Require the same support, i.e., the set of entries strictly above zero
  in every row. Separately require both to match the reference support.
  The reference is a sorted FP32 calculation, or simple renormalization for
  p=1. The count is the number of different entries across all rows, not
  the number of different rows, draws or requests.
* Require identical values. Retain the original strict-tolerance criterion
  and the graph confirmation rule as separate properties.

Summarize the matched bridge and new factorial separately, always
separating p=1 from 0<p<1. Record the maximum half-L1 distance per row.
This bounds neither model error nor sampling changes under an arbitrary
coupling. All settings concern a single PR. This is a robustness analysis
of the outcome definition, not an additional estimate of prevalence.
