# Separating invocation from timing in two NF4 changes

Follow-up to [BNB](BNB.md). The first measurement crossed the boundaries
between library implementations, Python calls and device replay. In the
four common workloads in that experiment, #1949 had eight cases of a
confirmed slowdown on graph replay with a confirmed win in synchronized
eager execution. #1746 had six confirmed replay wins and none in the
corresponding synchronized eager calls. The clocks differed too.

This is a targeted within-PR replication on fresh documents. Keep all
24 common settings, including the earlier inconclusive ones. None are new
PRs. A separate training or compiler comparison is outside this study.

## Questions fixed before this follow-up

1. Does the sign change survive a common synchronized wall clock? For
   #1949, count confirmed graph losses with eager gains over all 16
   settings and among the original eight. Count reverse cases too. For
   #1746, how often does a replay gain coexist with an eager effect
   **bounded inside** 1%? Record inconclusive observations separately.
2. Do CUDA event intervals bracketing the very same calls give the same
   result? This is an invocation-level device interval that may contain
   idle time. Do not treat it as the sum of GPU kernel durations.
3. If the host is given a head start, how does the measured interval
   change? Test eager and graph changes under the identical delay.
   In particular, does a gain in eager calls become a loss when work
   can be submitted ahead? This sensitivity check cannot determine all
   contributors to host or device time.

## Execution

Restore the original packed weights, historical dispatchers, exact Git
revisions and FP16 inference environments of BNB. Verify matching native
digests, model weights, signatures, order and observed native paths of
each representative. Restrict to the same models and the shared grid.
A cached forward updates one position after 128 fixed parent tokens with
batches 1, 4 and 16. A prompt forward processes 128 tokens with batch 1,
no cached history. Read the final logits in both. The old model creates
the cache once per request. Overwrite the final slot with NaNs before
each trial. Construction, instrumentation, copies into the fixed input,
activation checks, cache refresh, cache poisoning, model patching and
CUDA Graph preparation are outside timing.

Use 2WikiMQA in the existing LongBench archive. Sort record IDs, shuffle
with 39900652, retain only distinct leading 8000 characters with at least
2193 tokens for all four tokenizers. [Store IDs and text hashes](clock_documents.csv)
for three disjoint folds of 12 documents, plus one for preflight. A single
document supplies its first 16 non-overlapping 129-token windows to the
three nested decode batches. The next 128 tokens are used for prompt
processing. Reuse documents across changes, execution modes and models.
Do not count windows as independent replications. Freeze on CPU using
experiments.merge.clock_inputs. Confirm the stored IDs and lengths and
the matching model paths before execution.

Use experiments.merge.clock_suite --smoke followed by
experiments.merge.clock_suite with the original GPU environment and lock.
Six preflights with one document and one block check both modes. Production
uses one process for each change, model and fold. Every document has five
blocks in independent random orders. Within a block cross:

- The parent, a duplicate evaluation of the parent and the merge. Capture
  separate graphs for all three. Keep the original eager paths for both
  parent entries. Change all seven projections of each decoder block.
- Eager forward or one whole-model CUDA Graph replay.
- A synchronized start or preceding device work in the same stream.

Record start and end CUDA events around each invocation. Time the enclosing
event records, invocation and final synchronization on the host, and
record the host duration of the invocation alone. Both are elapsed times.
The latter may include backpressure or synchronization. Use the regular
wall latency and CUDA event interval of this **same invocation** in the
main comparison. Keep the result alive until after synchronization.
Use the same CUDA stream and block schedule for both clocks.

For the sensitivity check enqueue 66,825,000 clock cycles of device delay
before the start event, nominally 55 ms at 1215 MHz. Compare only the
interval between the two events. Check whether the start event was still
pending immediately after enqueueing the end event. Keep failures in the
analysis and give counts per arm. A trial with a completed start event
does not demonstrate complete pre-submission. Only call a setting fully
pre-submitted if every invocation of the relevant three arms satisfies
the check. A change with this intervention is consistent with sensitivity
to the delivery of work. Queue state, thermal conditions and scheduling
can also change. Do not estimate microarchitectural causes from timing.

## Numerical and statistical checks

Check all timed outputs for exact equality to their own untimed eager
reference. Require exact parent duplicates. Require exact old/new results
for #1746. Keep BNB's 0.005 local and 0.02 logit relative L2 limits
for #1949, checking each unique projection on a real parent activation
against the parent and explicit linear on the reconstructed weights.
Require finite results. Keep top-1, stricter checks, raw tolerances and
the dynamic cache comparison separate. Report sensitivity to requiring
the same top-1 predictions in all 36 documents. These are single
forwards. No claim of unchanged text generation or task-level accuracy.

Reduce each ratio (merge over either parent) or paired ratio of ratios
to a median over the five blocks of a document. Include all three
independent processes as there is no calibration in this follow-up.
For each parent use pooled sign limits over 36 document medians under
an independent common-median assumption, with Bonferroni correction for
24 settings, 12 quantities, both parents and both tails at 5% (ranks 7
and 30). Include regular eager and graph wall and event effects, delayed
eager and graph event effects, regular eager host duration, three eager
over graph interactions (wall, event, delayed event), and two delayed
over regular event interactions. A ratio of ratios divides paired
effects within a block before reduction. Require both limits and all
three process medians to support a directional result against both
parents. Show the envelope. Use 1% as primary margin around unity
with 2% and 5% sensitivities. For each component, require the duplicate
parent median ratio in every process to differ from one by less than 1%
(3% for host duration alone). Also show a relaxed 2% duplicate check for
the two clocks. Do not silently accept a failed duplicate as a null
result. Reuse of inputs across settings and a common driver process
within each fold limit generalization. These bounds concern this
finite experiment under the stated assumptions. No post-selection
test of the original eight settings or extrapolation to other changes.
