# When a smaller local percentage saving accompanies a larger model gain

This is a post hoc analysis of [the detector experiment](NMS_MODELS.md),
prompted by RetinaNet under #1704. The detector configurations were fixed
in advance, the contrasts on this page were not. No new PRs, timings,
or images are introduced. No retuning of the primary or detector gates.

## Paired differences

For each of the five PRs and seven detectors compare the first two settings
(only the score threshold changes) and the last two (only the candidate
limit changes). Compare PR effects within each configuration before
differencing them on the *same* image. The direction in all four metrics
is later configuration minus earlier configuration. Negative means the
PR became more favorable. This does not measure how fast the detector runs
after changing its parameters or how accurate it is.

1. Relative local effect in percentage points. At each site take the
   within-image median of matched new/old ratios minus one. Weight by the
   site's old median time over the sum of such times. In four single-site
   detectors the weight is one.
2. Sum of local median paired time differences, in microseconds.
3. That sum divided by the median old full-forward time, in percentage
   points. Times in separate runs do not directly measure a critical path.
4. Measured full-forward effect in percentage points, applying the change
   everywhere, from the matched new/old ratios.

Preserve all 70 comparisons. Require every local site and the model in
both settings to pass the existing checks on all 36 images and timing
A/A gate on both confirmation processes. Retain settings where a switch
occurs on just one side. If no request in either confirmation changes
code on either side, keep the pair as inactive. Additionally require the
paired difference in A/A ratios at model level to have median within
one percentage point of zero in each confirmation process. Keep this
diagnostic distinct from the original endpoint classifications.

For each of the four metrics take per-process medians of paired
differences and the envelope of the per-process two-sided order intervals
across both confirmations and all four combinations of old denominators.
The point estimate is the mean of the two original-denominator medians.
Also pool the 24 confirmation images and adjust the order ranks for
70 contrasts × 4 metrics × 4 denominator choices × 2 tails. These
sensitivity bounds assume independent images within and, when pooling,
across processes. They do not correct for this analysis having been
suggested by observed results. Require both checks for a robust sign.
Report a separate ±1 pp analysis on the observed model difference.
Endpoints may individually have unresolved magnitude.

## Ordering on different images

For each metric except the measured full-forward effect, record the sign
of the median paired difference on the 12 images in process zero. An
exact zero or disagreement across the four old denominator combinations
is an abstention. Compare to the model direction wherever resolved on
the other 24 images. Count hits, errors and abstentions for each method
over the same contrasts. These are descriptive diagnostics within a
single history, with reused inputs and post hoc analysis choices. They
do not validate a new test policy. A smaller relative local gain and a
larger full gain do not by themselves imply a reversal in the sign of
the change.
