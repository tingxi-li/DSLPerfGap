# Holding the number of switched sites fixed

An explanatory follow-up on Liger #1112 designed after SITES.md screening
and some confirmations, including the ResNet reversal. The intervention
changes the implementation on selected invocations, with everything else
on the original old path. It cannot hold activations fixed while changing
the module or identify an isolated effect of geometry. This study tests
the aggregate effect of placement policies on new inputs to the same models.
No prevalence or new PRs. Retain the complete eight original GroupNorm
settings. Apply the same pre-trained weights, operators, tensors, inference
configuration, timestep, preprocessing, numerical checks and full-forward
timings as SITES.md. This time draw three new sets of six batches per setting
using fold IDs 5, 6 and 7. Check and record non-overlap by source and encoded
image digest with the original three folds, or exact DDPM generator seed.
Reuse across settings is intentional.

## Selection before timings of any new inputs

For a given model, resolution and batch, let c_i be the number of calls with
one GroupNorm signature (shape, stride, dtype, groups, epsilon and elements
per group). Set K = sum of floor(c_i / 2). All three selection contrasts
below use the same K and disjoint positions within each pair. Derive the
order of actual calls using SITES.md. Ties follow forward order. For ranked
choices take the first and last K in a single ordering.

1. Within each signature take the first floor(c_i/2) versus the last
   floor(c_i/2). Confounders such as weight and activation values can still
   differ. This equalizes all signature counts.
2. Sort by elements per normalization group. Compare the K smallest sites to
   the K largest. This changes the mixture of shapes as well as the actual
   positions, even in the same network.
3. Sort by pass-0 isolated paired microsecond change after a buffer sweep
   on the original SITES.md inputs. Compare the K most favorable to the K
   least favorable predictions. Use an identical score for all occurrences
   of a signature. Censor this comparison if the screening inputs fail
   checks. Also evaluate the ordinary speed gate applied to each signature
   (at least 1.10x at screening). This is not an equal-K policy.

Retain stock, two all-old captures, first-only, last-only, all-new, the
width <=8192 policy and the union of the small and large sets. Preserve
identical selections under different labels as controls. Ship actual site
identities and selected sets. They are frozen on A100 for future replay. No
selection looks at the held-out or fresh full-model timing.

## Analysis

* Test the stronger claim that mixed geometry can dominate location. Predict
  a bigger absolute small/large contrast than early/late on ResNet. Report
  all models including the opposite outcome. Calculate differences from
  within-block times as percentages of all-old (see POSITION.md). Also report
  the four-arm residual, time of the joint set minus the sum of times of its
  components plus old. Retain both all-old denominators. No factorial test
  on a non-disjoint pair of plans. The control on replaced count alone cannot
  establish a mechanism inside a kernel.
* Check relative changes of every individual plan, complemented by the
  per-signature additive prediction using only isolated SITES.md pass 0.
  Use the same numerical, replay and A/A rules as SITES.md and BASELINES.md,
  including both denominator choices. As a stronger check here require all
  three fresh folds to agree. Margins ±1 and ±0.5 percentage points. A
  contrast is inconclusive when intervals cross a margin. Intervals describe
  conditional uncertainty and do not adjust for multiple settings.
* Require the screen's per-signature check and the fresh full-model check
  separately. Show stock agreement separately. Do not infer a causal effect
  of position from per-signature screening. Even successful targeted routing
  here is a case study. It does not validate a generally superior strategy.
