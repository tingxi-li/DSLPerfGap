# U. Does a single full-model benchmark support a rollout?

This is a follow-up to [TRANSFER](TRANSFER.md). In the 12-change
deduplicated panel, three PRs showed both confirmed faster and slower
full replacements. All three are included here. The paired conditions
and likely direction were **selected with knowledge of those results**.
This is a replication on other inputs and a test of an additive cost
calculation, with no new PR count. Do not estimate population prevalence
or traffic from these cases. No training, compiler change or hardware counters.

## Frozen pairs and forecasts

- [GroupNorm](SITES.md), Liger #1112. ResNet-50 GN, FP32, 224 × 224.
  Change only the batch size from 1 to 16. Each singleton is the first
  of the corresponding set of 16 images. The same transformations
  and weights and all 53 eligible positions are used. This is the
  benchmark extraction. Nominal comparison and top-1 agreement are
  against the matched all-old model. Keep stock output checks separately.
- [Paged attention](CACHE.md), vLLM #16828. TinyLlama, FP16, total
  length 2048, 22 layers. On identical tokens, vary the query length
  between two tokens and one. Adjust precomputed history to reach the
  same total. Use both historical dispatchers, cache layouts and writes.
  Measure last-token logits. Choose this smaller model to check a modest
  gain against the larger old cost at one token. Keep separate, resident
  matched caches per request and endpoint. No conversion during the test.
  Logits against the native reference must be finite and within relative
  L2 of 0.005. Also record the top prediction and direct old comparison.
- [Top-P](AIR.md), FlashInfer #2752. Qwen2.5-0.5B, FP16, cached step on
  the same 128+1 tokens at batch 16, including last projection and FP32
  probabilities. Change only the explicit renormalization argument from
  0.8 to 1. This is conditional on actually calling that API at 1. No
  random draws, token selection or further decoding. As before require
  identical cached logits and the nominal checks on output probabilities
  against both old and the sorted reference. Record support and top-1.

At each pair, stratum 0 had been faster and stratum 1 slower. Use
[the six earlier estimates](mix_forecasts.csv) at their archived
precision, **without refitting**, for the direction and magnitude forecast.
With k calls from stratum 1 out of eight, sum the two earlier per-invocation
paired differences d with multiplicities (8−k,k). Divide this sum by the
similarly weighted old durations for the percentage forecast. Estimate
the zero crossing by −d0/(d1−d0). For routing use the earlier d0 only
on stratum 0, zero on stratum 1. Units are forward calls with their actual
batches. These forecasts use paired median differences, not ratios of
geometric means or quantiles of a pooled distribution.

## New inputs and measurement

Use [deterministic inputs](mix_inputs.py) disjoint from the corresponding
reference panel. Four groups of eight resident inputs per process, three
fresh processes per model. For ResNet take 1,536 other images by row ID,
excluding the pilot, earlier SITES allocation and GUARD ranges. Other
vision studies may reuse rows. For TinyLlama take 96 other long MultiNews
documents. Exclude exactly the 18 source documents used by KV_HISTORY.
For Qwen use the original GovReport document partitions and nonoverlapping
129-token windows after all 768 reserved windows within each process,
1,536 total. Within a process several windows can share a document.
Record only IDs, offsets and digests [here](mix_inputs.csv). The image
digest is of the row key, text digests of the token IDs. Verify source
file checksums, unique input digests within model and distinct group IDs.

Capture old, another old and new separately for every slot and both
strata. Warm up, overwrite each input and check after poisoning the
outputs before and after the schedules. Runtime selection calls these
same graphs. All model setup, preprocessing, movement of inputs, cache
preparation and graph capture occur outside timing. The old and new
curves are full replacements. The fourth arm **route** uses new on the
predicted favorable class and old on the adverse class fixed above.
It is a diagnostic with a selected rule and separate graph and cache
resources. It is not a proposed dynamic server migration. For attention
an engine switching a sequence at a later step could require cache
conversion. This design does not measure that cost.

For each group put the eight distinct inputs in random order, then rotate
the assignment of stratum 1 to slots so that every input receives it k
times in eight shifts. At each k from 0 through 8, spread the two strata
as evenly as possible. For k from 2 through 6 also group like calls in a
contiguous run with unchanged membership. Reverse on alternate shifts.
Shuffle the shifts and within each shift the 14 schedules and, within
a schedule, the four arms. For each arm time **one uninterrupted sequence**
by GPU events on the same stream, without resets between invocations or
timers inside the sequence. Submissions are preselected. Keep the paired
order, actual per-slot choice, preparation and clock record. A preflight
loads all three integrations, checks all input groups and exercises
schedules without providing latency estimates.

## Analysis and possible falsification

Save all paired durations. The experimental unit here is a group of
eight inputs. Take the median over its eight rotations of each within-pair
ratio and absolute difference, then the median across groups within each
process. Use the first process for replication diagnostics and the last
two for confirmation. Within a process flag the old duplicate when its
median drift reaches 1%. Require all four groups valid on all participating
strata for all three processes to claim a confirmatory result at an
endpoint or interior point. Preserve estimated effects for all timings
with validity flags, even on failure. For interior schedules require both
endpoints valid. Interventions are never chosen from the new data.

Require the envelope of **every group median in the two confirmation
processes**, against both historical old captures, to be beyond ±1% for
a material effect. Also report directional evidence using zero, inside,
straddling, unstable and invalid separately. No population coverage claim
for that envelope. Show the mean of the two confirmation point estimates
and the arithmetic-mean sensitivity over the raw rotations. Report errors
of the original additive forecasts for every k. Also calculate a second,
diagnostic forecast from the two pure endpoints for the same measured
group. Neither implies that requests in a service add linearly.

Tabulate direct paired comparisons of route to both uniform assignments
and of grouped versus spread for matched k, shift and arms. Report
differences in percentage points of the corresponding all-old reference,
including the duplicate for sensitivity. Check the original zero-crossing
bracket for spread schedules by testing the floor and ceiling integer k
around the predicted fraction. Do not interpolate the observed switch
from fitted curves, discard mismatches or impute a monotone response.
The routed arm and a balanced mix are diagnostic scenarios. Workload
frequencies, serving throughput and application utility remain unknown.
