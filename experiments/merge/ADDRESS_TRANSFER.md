# K2f. Transfer the cost of an address guard to other model definitions

Secondary analysis of [K2b](FLAT.md) and [K2c](FAMILY.md). Chosen after
K2b and two K2c processes were available. The rule below is recorded
before starting the third K2c process. This is an analysis of held-out
architectures conditional on a known address guard, one change, and
deliberate selection by address exposure. No new GPU timings. No claims
of prospective validation or prevalence. Preserve all 21 target models
and both batch sizes. Keep controls in the ledger. Do not tune a
selection rule, calibrate against full-model outcomes or drop outliers.

## Question

An engineer can inspect the new four-element address test and knows how
the old model runs. Does the *amount* of data passing through changed
sites predict the excess cost of replacing all LayerNorm sites in a
different model? A single site may process many vectors, and the old
model's baseline changes the importance of a given cost.

## Predictions

Freeze the exposed-element estimate as primary. For FP32 **packed** K2b
local calls on process 0 only, use the single-invocation timer. Identify
calls switching to the two-kernel route. Confirm the activation
modulo condition and compute the sum of new minus old local paired
median microseconds times invocation frequency. Divide this one total
by the total number of exposed elements, also weighted by frequency,
pooling both batch sizes and all six source models. Include signed
values and controls with zero exposures. Require validity. Keep the
steady timer as a secondary check. No measured full-forward effect
enters this calibration. Record the total experimental cost for these
source signatures once, since the two timers share validation and setup.

For each K2c packed target, count the exposed elements from process-zero
call traces using only shape, post-contiguity alignment and weight
offsets. Multiply by the calibrated rate, divide by the packed **old**
forward time in process zero, and report signed extra percentage points.
Use the median of request medians for that time. A zero predicted change
is valid. Compare three constant-rate predictions calibrated with identical
source calls: per affected call, per affected row, per affected element.
Compare the zero estimate and two one-signature estimates using the same
per-element rate. For one signature take either the first or the largest
by element count, breaking ties by execution order, then multiply its
predicted per-call cost by total calls. Compare also the categorical rule
that flags any model with any predicted fallback. None requires a
measurement of the new model in the target architecture.

## Evaluation

Use K2c's original held-out packed new-vs-old results. Record every
target including eligibility, stability, uncertainty, full latency and
the within-block layout interaction. Show the positive group of 22
settings as primary, the 20 deliberately unexposed controls and all 42
separately. Use all valid stable settings for signed and absolute
errors of the point estimates, in percentage points. Primary metric
is mean absolute error. Report the median absolute error, worst case,
and a secondary absolute error in microseconds using the interaction.
Use the same-architecture relative time, not a difference of effect
ratios, as the reference. Report B=1 and B=16 separately and the
number of implementation classes with lower, tied, or higher mean
absolute error than the primary method. As a strict architecture
sensitivity remove all classes already present among the source six.

For flags use the original 1%, 2% and 5% K2c directions. Count hits,
misses, unsupported flags and non-flags on settings that resolve.
Unstable, ineligible and unresolved settings never count as true
negatives. Use the same settings for all methods.
Do not pool settings as independent events or interpret a timing model for one branch
as a general model of end-to-end performance. Source and target share
the fixed environment and image corpus. Timing costs exclude tracing
the target, setting up the model and measuring its old baseline.
