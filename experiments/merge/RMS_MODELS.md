# Does the newly exposed RMSNorm slowdown reach two actual decoders?

## Selection before model measurements

The [original deployment study](PUBLISHED_MODELS.md) selected all eight
public-panel admissions with a confirmed regression in their earlier
sixteen inputs. Using fresh perturbations adds **one** change to that
set, Paddle [#77098](https://github.com/PaddlePaddle/Paddle/pull/77098).
It regressed in six tests changing a published width by one. Keep the
original eight unchanged. This follow-up was designed after reading
the perturbations and source. It adds two consumers of the additional
change and no new optimization PR.

Use all eligible checkpoints from the [five-model filter study](WARPER.md).
Require standard dense decoder RMSNorm weights, BF16 computation and
the existing historical bindings' exact epsilon 1e−5. TinyLlama 1.1B
and SmolLM2 1.7B qualify. Their hidden width is 2,048, with respectively
45 and 49 calls counting input and post-attention normalization at every
layer plus final normalization. Both Qwen2.5 configurations use 1e−6.
Pythia uses LayerNorm. Do not silently alter these architectures or
the historical epsilon. Verify the model, source and token hashes used
in the earlier experiment. The two models share architecture and width.

## Workload and scope

Evaluate one complete forward to final-position logits. Use the unmodified
Transformers SDPA model outside the normalization substitutions. Use
the existing [input helper](warper_call.py) and the same deterministic
document ordering as the [greedy study](GREEDY.md) by process. Reuse
document prefixes across contexts and the first B requests for each
batch size. Replicate in disjoint document groups with an untimed
preflight, a first measurement, and two independent confirmations.
Disjointness applies between processes. Timing repetitions on a fixed
batch do not quantify variation over the document population.

* Prefill batch one at 63, 64, 65 and 512 tokens, plus batch two at 512.
  For width 2048 the eight-element path permits at most 64 flattened
  rows, as width must be at least 32 times rows. Crossing 64 changes
  whether four or eight elements are considered. **All widths still
  satisfy the four-element alignment requirement with native weights.**
* Decode the 512th observed token after a stock 511-token cache at
  batches 1, 2 and 16. Exclude cache construction and tokenization.
  The 16 settings are not distinct optimization changes.
* For each context compare aligned all-parent with a second capture
  of the same computation, merge only at the first call with every
  other call left on the parent, and merge at all sites. Measure
  pre-existing weight alignments, operator counts and dispatch
  separately. **Aligned full substitution** is primary.
* For a physical intervention repeat this quartet with the same trained
  weights copied before timing to storage shifted by one BF16 element
  from a 16-byte boundary. Both sides of that comparison use the shifted
  storage. This valid contiguous view prevents both vector paths in
  the merged implementation. It is a constructed layout, not the
  checkpoint's native placement. Compare the same historical parent in
  both layouts. Also measure the two [host dispatch controls](UNIT_DISPATCH.md)
  on aligned weights at every site. One disables width eight, the other
  disables both vector choices. Verify captured launch names and counts
  and the unchanged non-RMSNorm kernel multiset.

## Checking and timing

1. Directly check every substituted site against FP64 reference
   normalization with BF16 rounding after scaling, using the original
   per-element tolerance and FP32 reciprocal RMS tolerance. Check
   all weights, guards and inputs for modification. Check graph replay
   output against its own direct result. Require equal outputs within
   dispatch classes, including both parent layouts and the two ways
   of disabling vectorization. Log failures in preflight and stop if
   the instrumentation, guards, layout or local contract fails.
2. As with [BF16 attention](ATTENTION.md), evaluate the relative L2
   discrepancy of final-position logits. Require every request
   within 0.005 of its matched historical parent, finite values and
   equal argmax in every process for a valid model comparison. Report
   separately the stricter per-element test 1e−4 × (1 + abs(parent))
   and exact equality. Report comparisons of each historical version
   against stock separately. The library's order of rounding relative
   to scaling can differ. Include all measured arms even on a failed
   logit comparison, but exclude those timings from deployment
   conclusions. No accuracy, replacement safety or service claim.
3. Use 31 interleaved, randomized, CUDA-event-timed blocks per case,
   phase and process. Each recorded graph runs once after its own
   separate 256 MiB write. Run the first operator alone on a saved
   activation, an isolated sequence containing all calls on their
   respective saved all-parent activations, and the full model
   containing the actually propagated activations. A sequence includes
   no surrounding operations or intervening event. Capture and warmup
   lie outside the timers. Verify the saved activations on the
   selected documents. Record the per-process input and cache identity.
4. Apply the four-way confirmation envelope to both full and local
   comparisons. Within each confirmation compare with the two
   corresponding parent captures. Report the smallest 11th and largest
   21st paired new/parent ratios. A/A requires a median within 1% at
   model level and a factor of 1.05 or an absolute median gap below
   2 µs locally. Use ±1% for the full model and 1.20, 1/1.10 for local
   losses and gains. Retain inconclusive intervals and unstable controls.
   Report the two confirmation medians' midpoint against the first
   parent. Also show rank-4 / rank-28 envelopes, sign tail budget
   0.05 over 16 cases, three phases, at most eight contrasts, two
   controls, two processes, two tails and two measures. The calculation
   assumes independent blocks. Record first-only and all-site results
   separately. Never count an invalid model comparison as no slowdown.
5. Primary report counts presence of the fallback under native alignment,
   the effect by scope, and any detected model losses. Secondary report
   asks how changing the weights' physical alignment or forcing the
   fallback changes those conclusions. Keep a slowdown in an intervention
   out of the primary native deployment count. The measured geometry
   cannot establish how often a naturally occurring model uses it.
