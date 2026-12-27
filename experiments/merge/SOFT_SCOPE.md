# Do localized changes carry through to the whole model?

After [the split-column test](SOFT_PAD.md), the early bound check helped
on a uniform input in one schedule but stayed within a factor of 1.10
on the native scores. The reciprocal form had a different timing response
and was not exactly equivalent to division. This motivates a final
end-to-end check, specified before collecting the data below. We already
know this architecture family and its numerical behavior. This experiment
adds no independent PRs and makes no claims about training or other GPUs.

## Source edits

Use the #31821 parent and merge binaries as in [SHIFT_FULL](SHIFT_FULL.md).
Compare three controlled changes to the merge on the same target.

* Move the check on a vector store before computing its four results.
  This is the same padguard build used on site 454. Do not change the
  scalar specialization.
* Keep the original guard. Change only final division to multiplication
  by the explicitly rounded reciprocal, in the two normalization expressions.
  There is no parameter, conditional substitution or change to the scores.
* Apply both edits. Use the same compiler, flags, source, dependencies and
  target. Require original input hashes and recorded build digests.

These are experimental patches, never additions to the optimization
sample. Compare against the actual merge to measure their own effect.
Also compare each to the original PR parent and keep both reference arms
separate. An implementation can improve on the merge yet remain slower
than the parent. The main mechanistic contrast is the guard on its own.
Test if a benefit observed on a flat padded input extends to real data.
Reciprocal multiplication may change outputs. Keep any timing results
conditional on the specified output gates and report exactness separately.

## Design

All 144 actual positions in eight pretrained Swin architectures, FP16
batch one with actual masks. Width 49 takes the scalar path. Widths 64,
144, 196 and 256 use vectors of four FP16 elements. A 32-thread warp
covers 128 columns per vector iteration. Width 64 pads to 128 in this
specialization, widths 144 and 196 pad to 256. Width 256 needs no padding.
Report these cases and shifted versus plain roles separately.

Three independent processes per model, fresh disjoint image sets, no
sampling by output accuracy. Use one image for all isolated sites and
nine separate images for the network per process. Process 0 screens
and supplies isolated predictions only. Processes 1 and 2 confirm.
Include independent output allocations and captures for a duplicate of
the merge and a duplicate of the parent. Interleave all seven alternatives
randomly within each block. Require documented function and launch identity.
Use the same input allocation across isolated implementations. Full-model
graphs must have identical non-target launch multisets. All positions use
the indicated implementation throughout a forward. The stock model is an
additional numerical reference, not a performance denominator.

Check guards, direct versus captured outputs, input preservation, finite
values, every Softmax against FP64 before timing, and exact replays after.
Each local output must pass both the elementwise and distribution checks
in FRAMEWORK_EXEC. Require duplicate equality. Require the guard to
preserve outputs exactly versus the same arithmetic without the guard,
both locally and on the whole model. Arithmetic edits must not be
interpreted as exact unless observed. In each full-model contrast require
all local tests to pass on that execution, finite logits, relative L2 at
most .005 and unchanged first class versus its designated reference for
all 27 images. Separate numerical exclusions from unresolved timing. Do
not treat these inference checks as task accuracy or evidence of safety
on other prompts. No upstream deployment is proposed.

## Intervals and cost

Run 31 blocks per site in each SHIFT schedule. Estimate latency ratios via
paired medians and take the mean of confirmation estimates. Check duplicate
drift at each reference as in SHIFT. Use both references on both confirmations.
Report confirmation lower bounds above 1.20 (loss), upper bounds below 1/1.10
(gain), intervals strictly inside (1/1.10,1.10) and unresolved. Use ranks
11 and 21 and sensitivity ranks 4 and 28 with family 144 sites, two schedules,
two confirmations, two tails and seven contrasts with two references each.
For the full models run 21 paired blocks per image with standard graph
replay. Use the same ±1% rule, duplicate stability and ranks 2 and 8 on
nine images in each confirmation as SHIFT_FULL. No cross-model correction
is presumed. Predict absolute full-network change by summing isolated
process-0 differences, then normalize by held old time. Report all cases,
including forecasts that miss and all invalid outputs. This assesses
the utility of testing a plausible local remedy at the intended scope.
