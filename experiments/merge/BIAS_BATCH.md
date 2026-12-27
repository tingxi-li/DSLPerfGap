# Can the same set of local observations imply different model decisions?

This is a matched reanalysis of [Paddle #72225](BIAS.md) after seeing the
56 primary model decisions. All 11 confirmed increases over one percent
were at batch one. We already know about this concentration. Do not count
these pairs as another PR, pre-registered evidence or new hardware results.

## Invariant input to a test

Consider a binary decision using only the complete set of isolated Gather
measurements, model identity, precision, lookup input tensors, call order,
paths and counts. Exclude batch identity, other operators, process and
model timing. The isolated measurements in BIAS are reused, not repeated
independently across batches. Cross-check this setup against the per-site
table and index hashes in [the reader](bias_full_report.py) and constant
lookup and graph assignment checks for every batch. For a given model
and precision there is exactly one such feature vector, even if the
image batch differs. Any deterministic function of it has to render the
same binary warning on both inputs. Randomization without batch information
has equal marginal warning probabilities.

Restrict to 14 classifiers with at least one warm invocation, two precisions
and batch sizes 1 and 16, excluding both TinyViT first fills. In each
model–precision pair mark a forced error if one setting has a confirmed
loss and the other a confirmed gain or bounded change, using the same
model margin. Carry through unresolved points and A/A drift, but do not
score them as errors or successes. In each conflicting pair a batch-blind
decision has at least one error (one in expectation under randomization).
With more than two settings this generalizes to the smaller of positive
and negative counts in each feature class. This is a conditional
constraint on reproducing the observed labels, not the risk on new
images, an inference about unobserved true times, or a limit on tests
that use deployment metadata.

## Matched measurements

Use the scope capture for primary labels. Repeat the calculation using
the separately captured [choice panel](BIAS_PANELS.md), keeping these
outcomes separate because the images are shared. Check that the single
image is the first image of the corresponding group of 16. For each
matched pair of groups compute the difference of paired median percentage
changes (batch one minus batch 16), and separately the difference between
the two within-batch median absolute time increments in microseconds.
Keep the paired order bounds (2,8) in each confirmation against both old
references. Report their envelope, withhold decisions for drift in either
setting, and report whether the range excludes zero. A range containing
zero does not imply equivalence. There is no simultaneous claim across
models. This contrasts full deployments. It does not estimate the effect
of a single instruction.

## What does measuring the existing model buy?

Revisit the isolated-sum forecasts using **only process zero for prediction**.
For each schedule compare the first increment times the site count, the first
occurrence per distinct shape weighted by its count, and all positions.
Use the isolated paired median increment at each selected site. Use the
old model time observed during process zero of the same panel, either
holding the batch-one time fixed or measuring the appropriate old batch.
Take the median of nine group medians of 21 observations. These times were
recorded in interleaved comparisons. They are supplementary measurements,
not available to the batch-blind rules. Do not use any process-zero
whole-model merge observations in a prediction. Compare with predicting
zero increment and with observing a process-zero full comparison. The last
is more expensive and allowed to use merge timing.

Retain the one percent model threshold and two and five percent sensitivity.
Score false alarms and misses on determinate settings, report alarms on
unresolved and unstable settings separately. Calculate mean absolute
percentage-point error on all stable settings. Site counts reflect
measurements of one shape/position per model and precision, reused at both
batch sizes within a schedule. The proxy comparison is exploratory, with
no tuning or claim that these labels are a universal oracle.
