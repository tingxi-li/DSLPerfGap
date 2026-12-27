# Isolating proposal count and geometry in Torchvision #8925

This follow-up was chosen **after** observing the [detector](NMS_MODELS.md)
results for Faster R-CNN R50 FPN v2 and the public and constructed
benchmarks. This is replication on fresh images within one selected case.
It adds no PR, checkpoint or independent user to the main study.

## Question and sample

The original elevated-limit treatment changed both proposal count and a
later score threshold. The primary question here is whether replacing the
parent of #8925 by the landed implementation still adds more than 1% to a
complete batch-one forward at a limit of 4,000, with the default final
score threshold .05. Pair that result with the unmodified 1,000 limit
on each image. The parent uses a separate call per label for inputs above
5,000 boxes. The landed code moves this threshold to 25,000. Report the
observed branch in both, even if a configuration exercises neither change.

Take the next 36 validation images in the original hash ordering, slots
39 to 74 inclusive. Check both ID and file digest disjointness with the
three old preflight and 36 old formal images. Use the first old preflight
image for a code check only. Rotate the new images across three fresh
processes of twelve. Use every selected image, with no retries for
unfavorable outputs or timing. The [sample manifest](nms_cap_images.csv),
[selection and contrasts](nms_cap_plan.py), runner and analysis are
frozen before the new GPU measurements.

## Interventions

Use the same weights, FP32, one image, fixed software and eager execution
as the detector study. Change only the testing cap before RPN NMS. Keep
the final score threshold .05, proposal score threshold, IoU cutoffs and
all later caps unchanged. Check each historical operator against the
unmodified installed implementation at the **same** cap. Predictions
need not match across caps. We make no claim about accuracy tradeoffs
between the two detector settings.

For each cap evaluate the parent, its duplicate, the merged code and
installed release at both sites, and the complete detector with these
four arms plus RPN-only and final-head-only replacements. Capture the
stock tensors anew at each cap. Interleave arms in synchronized wall-time
blocks, using 17 local blocks after three warmups and 11 complete
forwards after two warmups. Trace the branch taken and calls made with
instrumentation outside timing. Recheck exact ordered indices, all
intermediate site inputs and final labels, boxes and scores before and
after timing. A disagreement with the installed comparator disqualifies
the affected contrast, even if the final detections match.

For the elevated RPN call only, keep the **observed** box count and
IoU cutoff .7 on each image. Cross these three dimensions locally.

* Box coordinates from the actual proposals or two uniform lower
  coordinates and two uniform upper coordinates plus 10, following
  the public generator.
* Original scores or independent uniform scores.
* Original feature-level groups, one permutation of those labels
  preserving all counts, or uniform draws over 5, 10 or 80 groups.
  Couple the uniform cases by drawing 80 labels once and using integer
  division by 8 or 16. For the original levels the group identity is
  a pyramid level. Treat the generated labels strictly as interventions.

Use one seeded draw per image for each altered factor, with the same
tensor reused whenever the factor has that value. Check input hashes,
sample sizes, group counts, ties and survivor counts. Randomize all 20
cells including the factual RPN call along with the factual second
site. For each altered tuple re-evaluate stock at that tuple, check
historical outputs against it and keep failures. No constructed tensor
enters a model forward. Changing geometry can change overlap, spatial
scale, rounding and the survivors together. Changing the number of
groups can change both native-call costs and the suppression problem.
Report effects of the specified replacements. They do not isolate
hardware mechanisms or the effect of a survivor count alone.

## Inference

Use each new image exactly once per setting. Compute within-block
new/old latency and latency difference, reduce to a median per image,
then report the mean of three process medians. The interval is the
envelope of the 3rd and 10th order statistics across twelve images
within **each** process under **both** old denominators. Require
agreement in all three processes. As in the detector panel, require
A/A median drift strictly below 1% per process in the model or within
a factor 1.05 or below two microseconds locally. Require exact checks
on all 36 images for the relevant arms including stock. Interpret
an inactive path as an inactive control, regardless of its latency.
Use a strict ±1% full-forward margin and local thresholds greater
than 1.20 for loss and at most 1/1.10 for gain. An interval within
the full-forward margin is bounded. Overlap with a threshold leaves
the directional claim open.

Report all 29 settings. On matched images also form the ratio of PR
effects (second setting divided by first), retaining each parent
denominator throughout. Use the same per-process order rule around
1, checking activity in either endpoint, exactness and A/A in both.
The four cap contrasts cover the two sites together, each site alone
in the model, and isolated RPN. The 36 local single-factor edges
cross box or score levels at fixed other inputs, and adjacent group
levels in the order listed above. A downward contrast alone is not a
gain. Report both endpoints. As a sensitivity check retain the above
rules and also require the pooled 36-image bounds with a Bonferroni
factor of 276 (69 tests, two tails, two old denominators, ranks 8 and
29). These intervals assume independent images conditional on the
process, with a common median for pooling. They exclude uncertainty
about selecting this model, optimization or corpus. Timing blocks,
factorial cells and caps do not increase the independent sample size.
