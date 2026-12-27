# From a non-final-axis Softmax change to an image classifier

Paddle [#38602](https://github.com/PaddlePaddle/Paddle/pull/38602) is
the remaining change without a model substitution among the eight changes
that pass both published and A100 panels and regress in the original 16
supplemental inputs. This case was selected after observing these results,
the [geometry tests](FW_DISPATCH.md), and the last-axis activation replays.
No performance observation on CoaT entered model or site selection. This is
a model transfer study on one change. It cannot estimate prevalence.

## Corpus and eligibility

Use timm 1.0.20, the published
[CoaT family](https://arxiv.org/abs/2104.06399), the in1k checkpoints
in [the release table](coat_weights.csv), and the pilot validation corpus.
Use all eight available pretrained names matching coat_* from this
installation. Validate every weight digest and load weights only. Examples
of the [224](https://huggingface.co/timm/coat_lite_tiny.in1k) and
[384](https://huggingface.co/timm/coat_lite_medium_384.in1k) releases.
Use the configured evaluation image transformation and the input resolution
of each checkpoint. In the unmodified model observe the Softmax inside every
factorized attention module. CoaT normalizes keys over tokens. In the
[CPU census](coat_sites.csv) each call has shape B by H by N by D,
with H equal to eight heads, N tokens including the class token and D
features per head. The source is strided following the QKV projection.
Keep all other execution, weights and layers unchanged.

The reviewed block reduction includes block-wide synchronizations in
a per-column loop. Require that all threads along x participate in the
last column group. Exclude incomplete shapes without launching them.
Do not pad the input or switch to another implementation based on speed.
The normal Tiny, Mini and Small models have at least one excluded site
(19 or 27 channels per head). They stay in the inventory. All five Lite
checkpoints have a complete packing at every site. Keep all 86 calls.
All eligibility decisions are based on the shape and the source code.
No assertion of a failure in an excluded model.

## Same mathematical operator in two layouts

The new code dispatches non-final-axis cases with inner extent greater
than one to its CUDA implementation. Unlike last-axis tests, the layout
here guarantees that this branch is exercised. Both historical bindings
require a contiguous operand. Preserve the logical (image, head, token,
channel) identity and take the reduction only over tokens. Always provide
a contiguous output in original model order.

1. In the primary layout, together, collapse the eight heads with the D
   features. Use B by N by 8D on the historical operator.
2. In split, take the smallest group of adjacent heads g dividing eight
   which allows a full x tile. Map contiguous groups of g heads to an input
   of size (8B/g) by N by (gD). This is one head except with D=40 where
   g is four. Treat the resulting operations as the same requested output.
3. Check pack and inverse exactly. Moving indices can change the number
   of outer rows, work per block, copy kernels, vector access and numerical
   reduction order. Keep both implementations within the same layout for
   the PR comparison. Count the copies and reassembly required to deliver
   the output in the full model. No comparison with the native timm
   runtime is used to decide a PR regression.
4. At fixed packing, use the same host-dispatch control binary as in
   FW_DISPATCH. Include the copy with unmodified launch choice (twin).
   Change only the requested block.x to four while holding block.y at
   its value from the merge and allowing the original grid calculation.
   Verify launch and output equivalence of merge and twin. This can test
   a work distribution hypothesis without inferring hardware counters.

## Per-model execution

* Use full FP32 and FP16 models with TF32 disabled. Batch 1 uses the
  first image of each matched batch of 8. Draw nine disjoint batches per
  process and three fresh processes with the same IDs across models,
  layouts and precisions. Keep the published depths and resolutions.
  The preflight uses a fourth slot. All inference is forward-only.
* Replay actual activations from the first native batch in every process
  at every site. Time the contiguous call alone, then the adapter on the
  original strided keys including packing and restoring output layout.
  Randomize phase order, layout and arm order in 31 paired blocks after a
  256 MiB write before each arm. Apply independent parent, duplicate
  parent, merge, twin and forced block configurations. Record launch
  parameters outside timing. Compare every isolated output against FP64
  Softmax rounded to input precision. Use the numerical criteria from
  framework_data.py. Report probability mass and relative L2 separately.
* Capture the entire forward from image tensor to classification logits
  with actual operator substitution. For each layout use the same five
  arms everywhere, plus one graph replacing only the first site by the
  merge and another replacing its complement. Keep all model insertions
  at recorded sites. Require identical multisets of non-target graph
  nodes within a layout after removing historical kernel calls. The two
  layouts need not have the same adapter nodes. Compare the recorded
  calculation with a fresh eager application of each arm. Keep images,
  sentinels and graph addresses fixed during a paired measurement. Time
  21 randomized interleaved CUDA graph blocks per batch, unflushed.
  Exclude validation, image transfer, graph construction and setup.
* Require all per-site checks, finite logits, relative L2 at most .005
  and identical top-1 for every image against all-parent in the same
  layout. Require exact parent/duplicate and merge/twin agreement. Record
  separate differences against the original classifier. Retain failed
  configurations. Do not replace examples. The always-native model gives
  numerical context. The study tests historical kernels transplanted into
  a real PyTorch model with public weights. It does not measure Paddle
  as a complete inference framework.

## Confirmation and interpretation

Use process zero for screening only. Require numerical validity over all
three processes. Keep new/old as the latency ratio. Measure ratios and
differences within a block. For isolated calls require the same margins
and 11th and 21st paired order limits as [the neighborhood experiment](NEIGHBORS.md).
Use both parent references in both confirmations. Require the same A/A
gate within 1.05 or below 2 microseconds. Identify losses above 1.20 and
gains below 1/1.10.

For a model, reduce the blocks to paired medians per batch. In each
confirmation use order statistics 2 and 8 across nine batch medians.
Require the interval envelope across processes and both parent references
to lie beyond +1% or below −1% of latency. Use an interior classification
only if it is strictly inside the margin. Keep unresolved separate. Require
the duplicate-parent median ratio in each confirmation to lie in
[1/1.01, 1.01]. Show 2% and 5% margins as sensitivities. Compare the
first site, its complement and all sites in each layout. Use a paired
ratio of ratios to test dependence on packing. Comparing forced-x against
twin keeps the control binary common. This control is exploratory.

For the main all-site question also report simultaneous bounds using the
18 confirmation batch medians pooled under the independent common-median
assumption. Include all 20 model/precision/batch combinations, two packing
choices and their interaction, two parent references, and two tails.
Use sign limits and Bonferroni over these 240 endpoints. The image inputs
are shared across conditions. Do not treat models, calls, batches or
layout choices as independent historical changes. A failure to confirm
does not rule out an effect outside the measured context.
