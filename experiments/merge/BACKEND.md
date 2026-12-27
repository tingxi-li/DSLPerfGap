# M2b · Does a prefill or decode change reach a real language model?

Targeted extension of M and [M2a](FLASH_TILES.md), after seeing the M
screen and the M2a correctness pass. The same two PRs are already in M.
We chose these before collecting timings on either intervention. The
experiment adds model paths, no PRs or independent projects.

## Histories and paths

Compare the parent and landing of [#3465](https://github.com/InternLM/lmdeploy/pull/3465)
on its own and of [#3510](https://github.com/InternLM/lmdeploy/pull/3510)
on its own. Intervening changes make these two distinct baselines. Use the
real [CUDA backend](https://github.com/InternLM/lmdeploy/blob/dccac60f1ec40c0a9cb2003962fd65abff3fc2b3/lmdeploy/pytorch/backends/cuda/attention.py)
in a private module. Verify source hashes against both revisions and
the module hashes of the same operator as M. The adapted wrapper retains
the historical forward method, initializes a single device, redirects
imports and logger, and omits unused classes. Neither ALiBi, quantization,
sliding windows nor tensor parallelism is enabled. The attention forward
includes the real write into paged storage, a prefill-only conversion to
dense K and V and the selected forward path. Page size 64. Allocate one
extra page and a consecutive block table for every request. Use separate
K and V storage, no cross-request sharing, batch one. Decode always writes
the final token. The adapter passes the model's own scale (equivalent to
the default at FP32 precision). For every graph check the number, names,
grids, block sizes and dynamic shared memory of these launches.

- #3465 edits prefill. For a fixed length, change every layer from the
  parent to the landed module. The targeted intervention restores the
  key tile to 64 with 8 warps and three stages retained, the narrow
  variant in M2a. Include decode with the same changes at 64, 1024 and
  4096. Expect no route change there.
- #3510 edits decode. The new split selection chooses 64 rather than
  four at these two geometries. The targeted control restores only the
  split count in the landed implementation. Include unchanged prefill
  at 64, 128 and 4096 and a 128-token chunk at 1024. Expect no change
  on those paths.
- Measure the old operator and its duplicate, the landed version and
  the targeted control on actual first-layer Q, K and V. Include writes
  and flattening. At full-model scope include these four choices, plus
  changes in the first and the first half of layers. Leave every other
  layer on the same old path. Include untouched Transformers SDPA as an
  additional control with its own native cache API. Do not attribute
  costs of adopting this backend to either individual PR.
- Predict a larger old cost jump than new from 64 to 65 in prefill, and
  attenuation or reversal of the short-input penalty with longer prompts.
  #3510 targets long-context decode. Compare short as well as long histories
  and report all bypass and unresolved cases.

## Models and requests

Use [two pinned Qwen models](score_path_models.csv) in FP16, Qwen3 0.6B
(28 layers) and Qwen2.5 0.5B Instruct (24 layers). Execute actual Transformer
layers in inference mode, substitute the attention interface, and keep
normal projections, normalization, positional embeddings, residuals,
feed-forwards and final logits. This is an operator integration on these
checkpoints and API versions. It does not time a deployed LMDeploy server.
The measured interval ends at last-token logits. No tokenization, sampling,
server queueing, initial prompt caching for suffix requests, graph capture
or compilation. Prefill cases with zero history do include the entire prompt.

The original QMSum source had no eligible unused contexts under the
length constraint. Use [VCSum in LongBench](https://huggingface.co/datasets/zai-org/LongBench)
instead. Sort IDs, exclude matches to the other two meeting panels by ID
or text digest, take the first 15 distinct contexts of at least 9,216
tokens under each tokenizer and require distinct 63-token prefixes.
Assign round robin, five per process. Retain digests in [backend_docs.csv](backend_docs.csv).
The [fixed workload menu](backend_grid.csv) contains 58 settings. Of these,
44 exercise the changed path and 14 bypass it. Contexts and prefixes recur
across lengths and models for paired controls. Use the same native SDPA
cache for a nonzero prefix at every arm, rematerialized at each request.
Prefix creation always runs outside the measured interval.

## Numerical gates and measurement

One untimed request per setting in preflight. For every timed request
record direct and replay agreement before and after timing, poison the
output buffer, change unused cache contents, verify suffix key and value
writes against the independent first layer, and check finite written
values, unchanged prefix and input hashes. Compare first-layer attention
and logits to native on the same tokens, and to the historical parent.
Reuse [the vLLM attention criteria](ATTENTION.md) of finite relative L2
no more than 0.002 and 0.005 respectively. Preserve elementwise limits,
equality and top-class agreement separately. Require equality of duplicate
old, of inactive changes and of the split restoration to old in #3510.
For an effect to count, require all involved arms and both old baselines
to pass every relevant request. Retain failed rows as diagnostics.
Also show a restriction to identical argmax throughout the comparison.
No task-level quality inference.

Three fresh processes per model. Randomize settings, request order, capture
and arm order. Warm graph replay at the first-layer operator and at full
forward, respectively 31 and 15 paired event blocks per request. No manual
eviction between layers. Estimate paired ratios and microsecond differences
within request by median, then across requests by median and exact empirical
percentile bootstrap. Treat process zero as exploratory. Report the mean
of the two later process estimates with the envelope of their intervals.
Call out a model direction when both intervals clear the same 1% threshold
and duplicate-old median drift stays below 1% in both. Use 20% loss and
10% speedup at the local site. Retain local AA diagnostics with the 5% or
2 µs rule. Show 2% sensitivity, sign and adoption versus native separately.
At adjacent lengths subtract PR differences in microseconds within matched
requests before summarizing. Use the same paired difference for restoration
and for the independent duplicate. Never compare unmatched request times.
