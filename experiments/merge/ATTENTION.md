# Does attention cost accumulate?

A replication and generalization of the previous TinyLlama result on the
same vLLM change, [#16828](https://github.com/vllm-project/vllm/pull/16828).
One change, four architectures or sizes, never four independent PRs. We
know the original pilot's measurements. Three models and the layer-count
study are new. Use the same unmodified pre- and post-change Triton task
functions and no replacement of QKV projection, rotary embeddings,
position handling, residuals, normalizations or readout.

* FP16, batch one, pinned pretrained weights. TinyLlama-1.1B-Chat, Qwen3
  0.6B, Qwen2.5 3B Instruct, SmolLM2 1.7B. These cover 1, 2 and 8 query
  heads per KV head and head dimensions 64 and 128. The launcher's range
  size must be a power of two, excluding the 7:1 Qwen2.5 0.5B geometry.
  Use a common total length of 512 or 2048, suffix lengths 1, 2, 128.
  Six Multi-News documents per fold after 32 reserved eligible documents.
  Keep each document and its final position fixed across the three suffix
  lengths. Require disjoint document folds within each model.
* Use native SDPA cached inference for the logical prefix and the reference
  logits. Copy the same keys and values into consecutive 32-token pages for
  each layout. Each measured call writes the suffix keys and values with two
  view copies per layer. Poison suffixes before verification. No scheduling,
  serving, dynamic paging, prefix building, decoding loop or sampling time.
  Single-request fixed-cache forward latency is the outcome.
* Measure at the first, middle and last attention using actual native QKV
  tensors with reads only and with suffix updates. Measure full forwards with
  a common all-old baseline, independent A/A, first 1/2/4/8, half, three
  quarters and all layers switched to new. Compare one middle layer, one
  last, and an evenly interleaved half. Verify whether the change across
  layer counts is approximately additive. Estimate slope with a free
  intercept per request and compare predicted cumulative changes from
  isolated attention plus writes with the observed full switch.
* Also switch K and V layouts separately and jointly under the old dispatch,
  and restore old V under the new dispatch via zero-copy views. Require exact
  agreement within the same algorithm. Keep native dense SDPA on a contiguous
  static cache as a separately labeled reference. No hardware counters.
* Follow PAGED.md for numerical checks against the native attention and
  final logits. Require finiteness, relative L2 <=.002 and <=.005 respectively,
  report elementwise and top-1 agreement separately. Retain failures as
  diagnostics. Use three fresh processes, 21 paired blocks per isolated
  measurement and 11 per full forward, with independent captures. Apply the
  same within-request then across-request summary, 1% material threshold
  and A/A rule as SITES.md. Do not aggregate requests as independent PRs.
