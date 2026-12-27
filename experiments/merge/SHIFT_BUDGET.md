# Equal numbers of site tests for full Swin predictions

This is a post hoc analysis of [the scope test](SHIFT_FULL.md).
The earlier accuracy table, the alternating site order, the errors at
32, 53 and 144 selected sites and the full-model outcomes were already
known. The comparison is descriptive. It tests why a difference arises
and cannot establish a novel policy. No additional PRs or GPU timings.

Keep batch one, FP16, the two historical changes, native penalties and
all eight models. Use the pass-zero isolated median paired difference
in microseconds at a site. No timing labels, error scores, full-model
results or confirmation-process site times enter the choice. A chosen
set estimates the sum of differences across all sites of that model.
The two replay regimes are separate predictors of the same target.
Use the all-sites replacement compared with the historical parent on
the two confirmation processes. The target is the average of their
median per-image paired time differences. Report mean absolute error
as a percentage of the old model's time. Average per valid model,
including unresolved performance comparisons, as in the scope test.
Do not use duplicate parents as additional models. Show the number of
excluded comparisons. Predicted effects above 1 percentage point are
an additional descriptive alarm, scored against separately confirmed
losses and bounded or faster cases only.

## Sampling

* At the first budget use one site for each shape in each model.
* At the second budget use the number of distinct mask roles per
  shape in each model. This allocation itself uses role information.
  Compare the first k occurrences, the last k, the two endpoints
  when k is two (otherwise first), one uniformly selected subset of
  size k, and the first occurrence for each mask role. In this
  inventory the first k and first by mask have the same positions
  and weights. Both mask groups within a mixed shape are equal in size.
  Check this directly. Do not infer it for another architecture.
* Each shape estimate weights its selected mean by the number of
  occurrences. Role sampling weights by role multiplicities. Include
  an unstratified uniform subset at the same total size within each
  model, scaling its mean by the number of sites. At either budget
  enumerate all subsets or use exact subset-sum multiplicities. Average
  absolute errors after each draw, never after averaging predictions.
* Count selections whether the corresponding model outcome passes
  or fails the numerical gate. Give a work proxy for one pass through
  the old and new sites, using pass-zero median times. This omits the
  setup cost, A/A, evictions, repetitions, the model reference, tracing
  and validation. Equal site count does not imply equal time.

This study does not test a detector on a fresh PR. In particular, both
changes affect related code in the same project and all eight networks
share the alternating-window family.
