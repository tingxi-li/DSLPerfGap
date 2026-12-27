# Trace-driven workload tests for the small-batch path

The synthetic #29354 and #39016 smoke runs showed large effects for highly
concentrated assignments at the cutoff, including a tied-weight control.
Test the first change only against a positional sample of real expert ID
arrays. No timing or expert ID distributions for these traces were used to
select positions. The dataset documentation and array shapes were visible.
This is one deliberately selected PR. It adds no observations to PR rates.

## Source and eligibility

* Expert IDs and metadata by whitebadlabs, [MoE routing traces](https://huggingface.co/datasets/whitebadlabs/moe-routing-traces/tree/7dd8d9cca234d89d4a39fe714855a04beff48477),
  revision in trace_sources.csv. [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
  We subset requests, group assignments, and derive counts and new paired
  timings. No prompt text. Use all four served models sharing the same 1,200
  prompt set in the [data card](https://huggingface.co/datasets/whitebadlabs/moe-routing-traces/blob/7dd8d9cca234d89d4a39fe714855a04beff48477/README.md).
  Batch one, prefix caching, greedy decoding, limited generation. These
  traces have expert IDs, without gate scores, hidden states or weights.
  Original data may reflect implementation and quantization choices.
* Use the common unique prompt IDs with at least eight routed prefill rows
  and one decode row in each file. Keep the first eligible occurrence. The
  restriction leaves 972 of 1,198 identifiers, with disproportionate loss
  among code requests. Do not estimate deployment frequency. Use two groups
  per domain (math, chat, code), each of eight disjoint prompt IDs in each
  process. Use the supplied calibration split for pass 0 and disjoint
  halves of a prespecified ordering within holdout for passes 1 and 2.
  Order by the digest of a fixed salt and prompt ID. Do not select by IDs
  of routed experts. Use the same prompt grouping for all four models.
* Use the TP4 [gpt-oss-120b](https://huggingface.co/openai/gpt-oss-120b/blob/main/config.json)
  dimensions from #29354. Also use TP1 dimensions of
  [Qwen3 30B](https://huggingface.co/Qwen/Qwen3-30B-A3B/blob/main/config.json),
  [Qwen3.6 35B](https://huggingface.co/Qwen/Qwen3.6-35B-A3B/blob/main/config.json)
  and [DeepSeek V2 Lite](https://huggingface.co/deepseek-ai/DeepSeek-V2-Lite-Chat/blob/main/config.json).
  One BF16 projection pair per model per process, reused at every layer.
  Sample Gaussian weights scaled by inverse square root of fan-in. Use
  one activation tensor and positive softmax gate weights per request
  group, fixed across assignment patterns and layers. This holds the
  operator code, values and geometry fixed while varying the addressing.
  No claim of numerical equivalence to the upstream models or actual
  latency of a server. Use the actual #29354 unquantized code throughout.

## Interventions and analyses

* M is the largest integer satisfying 4 M k <= E. For each MoE layer use
  the first or last M routed rows of a single prefill from the first
  request, or the first or last decode row from M separate requests.
  Synthetic batching replays routing IDs, with no timing or arrival
  information about concurrent requests. These are short contiguous
  slices, not whole long prefills. Compare IID assignments as in ROUTING.
  Check all IDs for bounds and distinctness within a token. Compute the
  number of distinct experts, expected padded tile count and per-layer
  times for all five cases. Keep calibration and held-out IDs disjoint.
* Verify all outputs exactly against the original kernel and A/A graph
  and against separately evaluated FP32 experts with relative L2 <= .02.
  One paired 31-block test, both scratch preparation and immediate repeat,
  for each request, layer and version. Use six request groups as clusters
  within process. SITES.md definitions apply. Measure the calibration cost.
  A latency sum over all positions under these controls is a proxy for the
  sum of isolated calls only. This study is complementary to whole models.
* Hold out pass 1 and 2 timings for all labels. Test per-setting detection
  of at least one layer with consistent >20% loss (lower endpoint in both
  holdouts; alert from screening median >20%, include a 2 us sensitivity).
  Equal budgets 1, 2, 3 and 5 measured layers. Compare first, last,
  alternating extremes, fewest distinct experts first, most first, and
  uniform without replacement. Use average ID counts in the calibration
  group and break ties in layer order. No timing-based selection. Assume
  IDs already available and report that dependency. All layers have the
  same dimensions. Compare both any confirmed layer and the same alerted
  layer. Also report whether the aggregate isolated-call latency changes
  predictably by distribution. No inference treating layers as PRs.
