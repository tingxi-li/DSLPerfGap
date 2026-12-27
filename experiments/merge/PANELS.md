# From a timing table to an A100 gate

Post-hoc descriptive check of the **15** changes in the new part of A
with a table dimension match. This uses the body snapshots already coded
in EVIDENCE.md. The A100 screens, admission counts and adverse changes were
already known. No selection or primary decision changes.

Read the operator table for the tested change. When many variants appear,
use the replaced comparator and the proposed final implementation. Extract
measured levels and compute new/old rather than interpreting percent signs
or reviewer statements. Count unweighted table rows. Use the ratio of times
rather than throughput. Report all rows of the selected panel, the released
dimension overlap, and the A100 result separately. For multiple factorizations
of a flattened row count keep a single geometric-mean ratio and show the
number of underlying rows, range and line landmarks. The full-panel
statistic retains every original factorization.

|PR|before → after|join or limit|
|---|---|---|
|[FlashInfer 2119](https://github.com/flashinfer-ai/flashinfer/pull/2119)|0.5.2 → final multi-CTA radix|256000 vocabulary, batch 4, k, distribution. Ada example. Which of the top-k interfaces is timed is less explicit.|
|[FlashInfer 2752](https://github.com/flashinfer-ai/flashinfer/pull/2752)|top-p before → after|H20, batch, vocabulary, p. Random normal then softmax, unlike the release generator. See AIR.md.|
|[FlashInfer 588](https://github.com/flashinfer-ai/flashinfer/pull/588)|after only|Handle the reference to a second PR separately in APPEND.md.|
|[SGLang 16273](https://github.com/sgl-project/sglang/pull/16273)|PyTorch two streams → JIT|B200, item and batch sizes|
|[SGLang 17305](https://github.com/sgl-project/sglang/pull/17305)|exclude the late-bound RMS sweep|Different comparator, also see BINDING.md.|
|[SGLang 18844](https://github.com/sgl-project/sglang/pull/18844)|FlashInfer → v2 plain RoPE|query and KV head counts, NeoX flag and batch. Integration pending in PR description.|
|[SGLang 20976](https://github.com/sgl-project/sglang/pull/20976)|compiled → JIT|H100, size|
|[SGLang 24756](https://github.com/sgl-project/sglang/pull/24756)|general → decode|H200, batch|
|[SGLang 29281](https://github.com/sgl-project/sglang/pull/29281)|Triton → CUDA|B200 case name. Calls in the trace only used in sensitivity.|
|[SGLang 4639](https://github.com/sgl-project/sglang/pull/4639)|original → 16 items|per-token SGL column only, batch × length. Exclude the intermediate write-only ablation.|
|[vLLM 26234](https://github.com/vllm-project/vllm/pull/26234)|old → new|tokens, hidden, dtype|
|[vLLM 27931](https://github.com/vllm-project/vllm/pull/27931)|base → PR|H200 without residual, vLLM column, batch × length, 128 times heads|
|[vLLM 29512](https://github.com/vllm-project/vllm/pull/29512)|before → after|SiluAndMul custom op, batch × length, half input width|
|[vLLM 44173](https://github.com/vllm-project/vllm/pull/44173)|baseline → PR|H200 FP8, M, hidden 2048, group 128|
|[vLLM 46643](https://github.com/vllm-project/vllm/pull/46643)|fallback → PR|B300, tokens, hidden 6144, BF16, top-k 8|

Apply the same geometric speedup ≥1.10 and worst ratio ≤1.20 rule as a
descriptive decision on each panel. No claim that this was an upstream
policy. The release rows are a subset selected by another team. The
upstream values can be on another device, timer, implementation and input
distribution. This checks the **evidence** for the development scenario.
Differences in decisions are not estimates of a hardware effect. A reported
point above a threshold has no local independent confirmation attached.

To reproduce the extraction, supply a mapping from PR URL to raw body
object (the same input as ledger.py). The SHA-256 after CR removal must
match the coded snapshot. Body edits require a new audit. Only derived
ratios, line numbers, match counts and summaries are distributed.
