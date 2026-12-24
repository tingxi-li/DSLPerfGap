# Unified paged attention after a workload reversal

Follow-up prompted by run 0 of the external experiment. In the selected
[vLLM PR](https://github.com/vllm-project/vllm/pull/16828), a mixed batch
sped up while one decode batch took over twice as long. This check
does not add positives or tune a policy on the external evaluation. Use
the two [extracted wrappers](https://github.com/IBM/swe-kernel-bench/tree/d3c2fb0179f9de8ab242b6b83eeb4da96a1797b1/src/swe_kernel_bench/entries/vllm-project_vllm/16828/e0)
without changing kernel source. They take different KV layouts. This
comparison includes which attention kernels are called and the data
layout each kernel reads.

## Cross the varying factors

Use 2 KV heads, 128 dimensions, BF16, causal attention, no window, block
size 32, and a 2048-page allocation throughout. Cross 8 and 16 query heads,
two vectors of total lengths (1328,18,463) and (523,37,2011), and four
vectors of new query lengths (1,1,1), (1,1,2), (1,1,129), (1,5,129). For
each total-length vector, hold the exact KV cache and page tables fixed.
Take suffixes of the same query blocks, using the first eight heads for
the smaller configuration. The second vector introduces only one non-decode
row. The old path adds a separate context launch when max query length
exceeds one. Include the two released sliding-window settings in checks
of the existing matrix, separately from this intervention.

Compare each output against explicit dense causal grouped attention
with FP32 operands. Retain the benchmark's original pairwise check, too.
Use 31 randomized graph blocks after immediate repetition or 256 MiB
preparation, without KV population. Repeat in a second process.

## Cached TinyLlama forwards

Use 16 separate GovReport documents, indices 72–87 of the Pythia
eligibility list, split evenly over two independent runs. Tokenize for
TinyLlama. Keep the same documents at each length. Use the pretrained
TinyLlama-1.1B-Chat model in FP16 and batch 1. At a total of 512 and 2048
positions compare the last token and a chunk of 128 new tokens. Use
the same final token at both chunk sizes. Each layer has 32 query and
4 KV heads of width 64. The attention page size is 32. Input K and V
for the prefix come from an ordinary pretrained native forward. Give
each implementation the same logical prefix in its own cache format.
Use consecutive physical pages. Populate only the new positions in each
measured forward, with two PyTorch copies to views of the corresponding
cache layout. Record this cost separately at an isolated middle layer.
Verify the cache contents for isolated queries. The extracted tasks alone
do not include those writes.

* Keep the model's projections, positions, residuals, MLPs and LM head.
  Check one-token logits against native cached SDPA. Isolate the layer
  at zero-based index 11 using native captured activations and both
  release wrappers. Compare to the original model attention output.
* Time complete final-token forwards with all 22 sites using the old
  path, a second old capture (A/A), a single site switched at layer 11,
  and all sites switched. Use independently populated caches per layout
  with the same values. Use a fixed context for each replay. This is
  an integration study without vLLM's scheduler, allocation, prefix
  population, sampling, cache management or network. No server throughput
  or natural traffic mix is inferred.
* Keep the main inference numerical budgets, relative L2 at most 0.002
  for attention and 0.005 for logits, finite values and top-1 reporting.
  Record strict elementwise comparisons. Report timing even when a check
  fails, without counting an invalid result as a successful replacement.
  Interleave graph replays, bootstrap paired requests and use the same
  1% practical margin and two-run A/A requirement as in PROTOCOL.md.
