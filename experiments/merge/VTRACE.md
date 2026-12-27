# What survives on inputs captured from classifiers?

This panel connects the empirical [framework study](FRAMEWORK_EXEC.md)
and the [model-site inventory](vision_ops.csv). Before collecting these
timings we knew the synthetic results of the 40 historical changes, the
CPU shapes and the classifier Gather observations. No prior measurement
of the following activation replays informed their selection. This is
new workload evidence on shared changes, not an independent PR sample.

## Frame and exclusion ledger

Use every forward LayerNorm and Softmax change in the added OneFlow
and Paddle frame, including failures and changes that missed the original
gate. Use every eligible occurrence from the existing 27-classifier CPU
inventory. Require real matches on CUDA. None of the archived inputs,
predicted behavior, numerical errors or timing thresholds may select a
model or implementation. Report all missing cases. The execution context
is the isolated historical routine on inputs of an actual model. The
models themselves still execute their native forward pass. Do not infer
model speed changes from these replays.

The [frozen workload menu](vtrace_sites.csv) enumerates 464 normalization
and 227 probability calls in 18 models with released weights. The other
nine models have no eligible sites. Eligible CPU LayerNorm calls use
contiguous operands, a contiguous result, one final width, two affine
parameters and epsilon 1e-5. Softmax has a contiguous input and output
and a final reduction dimension. Do not decompose fused attention or
materialize a call missed by the GPU observer. Match module path,
operator and invocation ordinal, with input shape, datatype, reduction
axis and epsilon checks. Record the complete event inventory and require
agreement with the ordinary GPU predictions. Preserve evidence if a
site disappears, the precision differs or a forward fails. Images use
the same transform and locked corpus as in the Gather classifier study.
Use 16 fresh image indices in each of three separate processes, with the
first image alone at batch one. The three groups of images do not overlap
each other or the classifier Gather study. Use another group for preflight.
Earlier studies may share images. Use the same image IDs across models.

## Commissioning amendment before timed observations

The first full preflight failed on FP16 ConViT g01p. Its GPSA modules
create an unregistered relative coordinate tensor using the default
floating type. The FP32 tensor could not feed an FP16 linear projection.
Retain that failure in attempts/vtrace0 and the runner in provenance/vtrace0.
For g01p and g01n only, use the FP16 default floating type during both
FP16 inference passes. Restore it before replay. Check all their GPSA
coordinates by rebuilding them with the normal FP32 default and requiring
exact agreement after widening. Leave the network source and parameters
unchanged. Mark this configuration in the setting table and separately
report outcomes discarding these two models in FP16. Recommission every
model. Do not count a recovery as success of the unmodified default setting.

## Scope and counterfactuals

For each model use evaluation mode at FP16 and FP32. Match the CPU
inventory's no_grad context. In a CPU-only instrumentation check,
inference_mode did not expose the two low-level ATen events. Using
no_grad exposes all 691 and leaves the logits unchanged. Gradients
and updates are disabled throughout. Observe input tensors
at invocation, without reordering rows. Flatten leading dimensions as a
view. Use the unmodified affine parameters in LayerNorm. Copy the tensors
to separate guarded allocations with the alignment used by the standalone
historical tests. Preserve incoming strides and pointer remainder in the
ledger. This does not measure any cost of a layout conversion. Use the
same input in every PR for the operation. Do not approximate a model
distribution by drawing a random normal tensor.

* At batch one use every position, even on repeated shapes. This gives
  11,984 site, precision and PR pairs per process. The primary menu is
  these positions, including occasional exact matches to previously
  tested dimensions. Flag those and check fresh shapes separately.
* For each of the 40 normalization and 33 softmax shapes, use the first
  occurrence in the frozen roster as a representative. At the same
  site also use batch 16. This adds 1,248 real inputs per process.
* On these representatives, at both batch sizes, separately substitute
  the synthetic activation generator from framework_data.py, keeping
  the shape, precision and any affine parameters identical. These 2,496
  controls per process test the effect of changing the activation. Use
  the same artificial input across PRs and fresh seeds across processes.
  Preserve a validated side even if the other input fails. Require both
  sides in matched comparisons.

## Protocol

Re-use the exact previously built historical libraries. Check the
standalone high precision reference, bounds, auxiliary outputs and
variance conventions in [the original protocol](FRAMEWORK_EXEC.md).
Report both strict and alternate statistics and the separate distribution
diagnostic for probabilities. Invalid inputs, unsupported invocations
and drift are never confirmed successes. Require a pristine old duplicate
for numerical agreement. Check input and guard integrity, kernel identities
and output after direct launch and graph replay. Check outputs after each
timing against validated snapshots. Use the same initialized stream.
Cache preparation and graph capture are outside event pairs. Record the
first-process setup and host elapsed time for all timed arms.

Each valid input has matched old, duplicate and new arms. Interleave the
real and synthetic arms within each paired block if both are available.
Use 31 randomly ordered blocks for a single graph replay after a 256 MiB
write and separately following an immediate replay. The former matches
the primary graph timer of the original synthetic menu. Randomize model
settings, eligible sites and PR order, with different input groups and
processes for screen and both confirmations. In preflight visit the same
settings and sites, use another input group and do not collect timings.

Use the first process as a screen with a new/old median above 1.20 as
an alarm. For each confirmation require the paired 95 percent bootstrap
lower bound above 1.20 against both old denominators. For gains require
all four upper endpoints below 1/1.10. Require the AA point within a
factor 1.05 or below 2 microseconds absolute difference in each
confirmation. Also report a 2 microsecond lower bound for the increment
and simultaneous order bounds with family size
15,728 × 2 schedules × 2 denominators × 2 confirmations × 3 endpoints.
Consider limits separately on each observed session. Report point estimates
as the mean of the two confirmation medians. Do not treat sites, batches
or images as independent histories.

## Testing analysis

Compare the historical graph development gate and 16 synthetic held
workloads with the new batch-one menu. Keep the same PR as the unit.
Separately report PRs with any confirmed example, those with none on a
fully checked frame, and those with incomplete information. Count
comparisons by PR and by PR and precision. Treat previously failed gates
as a separate diagnostic. Preserve missed and unnecessary alarms.
A confirmed regression in isolation need not affect full inference.

Compare common per-PR per-precision test counts of 1, 2, 4 and 8 on the
batch-one representatives. Keep the first model-site occurrence fixed,
before seeing any measurements. Evaluate the prescribed ordering and
the same descriptor-based extreme, boundary and path orderings as the
40-change study. Compare to most frequent, widest model coverage, first
in model order and exact uniform without replacement. Ties for frequency
or model count go to the earlier site. All lists charge an attempted
representative against the budget, including numerical failures. Require
both a first-process alarm and confirmation at that same site for joint
detection. Report how many positives are unreachable even with a full
representative menu. Show detection of a PR-precision with any confirmed
batch-one site including repetitions. Also report unconfirmed or invalid
warnings, and the gap between number of occurrences covered and detections.
Shared code and common call sites preclude independent-binomial inference
across rows. No strategy was selected on these timings. A result here
does not establish a general method.
