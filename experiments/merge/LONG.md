# An 8K user report and two subsequent optimizations

**Exploratory issue-directed replication.** After the 512/2048 pilot and
new suffix timings, a search for references to
[vLLM #16828](https://github.com/vllm-project/vllm/pull/16828)
found [#18152](https://github.com/vllm-project/vllm/issues/18152).
The issue opened on 2025-05-14, eight days after merge. It reports much
slower 8K prefill on A100 40 GB. The author does not specify a model,
attention geometry, chunk size, software environment, tokenization or
timing procedure. We cannot verify the exact setup or observed numbers.
It is evidence of a user's concern. The diagnosis below is ours.

Two follow-ups reference #16828 and address different paths.
[#19152](https://github.com/vllm-project/vllm/pull/19152) adds split KV
when parallelism is low, and
[#20308](https://github.com/vllm-project/vllm/pull/20308) shortens the
inner loop for prefill. No assertion that either was motivated by #18152.
Keep the environment fixed as in CACHE.md. Only #19152 is a newly
examined PR here. #20308 was already present in A. No additional
prevalence or method-validation samples.

## Local test

* Compare all three historical changes to their *own* first parents. The
  file is byte identical from the merge of #19152 to the base of #20308.
  Do not attribute any intervening changes to these PRs. For #16828 use
  the Git operators, cache writes and V1 forward from CACHE.md. For both
  later pairs substitute the respective committed unified attention function
  through the same post-#16828 V1 adapter, keeping the cache writer and
  surrounding code fixed. Attribute effects only to the selected file.
* Intervention on #16828. Limit the number of tiles only in its 2D loop.
  For power-of-two ratios 1, 2, 4 or 8 dividing 16, the last valid position
  in a query block is bounded by min(T, T−Q+(j+1)Bq), where Bq is the
  query block width, j is zero based, T includes history and Q is the
  current window length. This is algebraically the
  [subsequent limit](https://github.com/vllm-project/vllm/commit/22dd9c2730dc1124b9d0ac15fff223d0b8d9020b)
  adapted to the original kernel. Keep the entire original layout, tile
  size and dispatch. Verify the altered source by a single replacement.
  Count loop tiles analytically for participating blocks only. No counters.
* Batch one, 32-token pages and FP16, contiguous storage. Four configurations
  of query heads, KV heads and head dimension including those of the three
  models below and (32,8,128). Total length 512, 2048 or 8192. Current
  query length 1, 2, 128, T/2 or T. Also 8000 with no context to cover
  the decimal interpretation of 8K. Use the same random normal arrays per
  geometry and process, sliced at these lengths. No history in a full prompt.
  Validate every output against a separate tiled FP32 causal implementation,
  record a .002 relative L2 check, stricter elementwise checks and exactness.
  Log actual dispatch names outside timing. Old duplicate is an independent
  capture. Three independent processes, each with 21 paired, randomized
  CUDA event blocks per cell and pre-event 256 MiB scratch. Require
  stable old duplicate (<5% or <2 µs), report paired 95% bootstrap
  intervals on the two held processes and a 20% loss, 1.10 speedup.
  Preserve all cases. A single input per process cannot support a claim
  about the distribution of user requests.

## Complete forward

* Qwen2.5-3B Instruct (16,2,128), Qwen3-0.6B (16,8,128) and SmolLM2-1.7B
  (32,32,64) within configured context. Keep 18 QMSum meeting contexts
  from the pinned [LongBench](https://huggingface.co/datasets/THUDM/LongBench/tree/5e628be450b7e67fb7ae6e201bd6d8f7056f7672)
  collection. In document ID order take the first 18 with at least 8192
  IDs and distinct 8192-token prefixes under **each** tokenizer, rotating
  through three folds of six. Keep the same source documents across models.
* Process the whole 8192-token prompt in one forward with cache writes,
  no initial history, first logit vector and argmax. Measure all layers old,
  duplicate old, new, new with the causal bound only and the four source
  snapshots listed below. Use one graph per
  arm, seven paired event blocks and a warm replay on each document. No
  scheduler, input transfer, tokenization or stream of concurrent requests.
  This measures prompt forward time. User-visible TTFT is outside the design.
  Batch size one on the explicit Triton path. Default backend selection
  on A100 is outside this study. Validate last logits with growing storage reset to
  two different finite sentinels. Apply .005 relative L2 vs native SDPA,
  retain argmax agreement and all pairwise differences. For attribution
  require the intervention vs new to meet the same accuracy criterion.
  Require exact duplicate-old. Apply the SITES.md request-level 1% effect
  rule. Report all settings and nulls.

## Predictions

The original 2D post-merge kernel always visits the entire length. For
Q=1 the bound should skip no tiles, so a strong benefit there would
weaken the proposed explanation. For Q=T at 8192 it should remove almost
half the tiles. Measure the fraction of a *positive* prefill penalty
recovered as (new−bounded)/(new−old) at the same input. Retain values
outside [0,1]. Do not claim that 50% fewer tiles means 50% less latency.
Compare this to #20308 on its own parent. #19152 should preferentially
benefit the decode case where the dispatcher enables splitting. No
threshold or implementation is chosen from this panel's results.

## Source persistence across tagged snapshots

Before running this panel we added a check of the current tag targets
in long_tags.csv. Include the unified operator at v0.9.0, the first
parent of #19152 (also v0.9.1), the merge of #19152 (also v0.9.2)
and the merge of #20308 (same AST as v0.10.0 after dropping imports).
Each enters both the local and complete comparisons against the same
#16828 parent. The parent's two attention files match v0.8.5 after
removing imports and normalizing one allocation in a ROCm-only branch.
The V1 adapter at v0.8.5 matches the parent exactly. Verify these
relations at source load, including byte identity of the CUDA writer
source across tags. Keep the environment, V1 integration point, non-ROCm
branch and workload fixed. Attribute no difference between snapshots
to a specific intermediate PR. See SHIP.md for timestamp caveats.
The issue predates the publication of v0.9.0. A historical binary,
full release environment and link to this issue's configuration remain
unverified.
