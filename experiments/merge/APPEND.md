# When preparation is shared across layers

Two purposive, separate studies of the same header in FlashInfer. The
selected PRs, benchmark, and reports of before and after latency were visible
before grid definition. #588 repeats released case 48. Its 17 performance
results and the 16 public cases passing the gate were available. The released
input generator already provides per-token information. #3524 is new. Neither
experiment changes earlier denominators. No pooling or rate estimate here.
After cross-checking PR overlap before any of these CUDA launches, add the
remaining 17th released tuple (32 heads) to bridge all released inputs.
See provenance/append0 for the pre-audit version.

* [#588](https://github.com/flashinfer-ai/flashinfer/pull/588) gives an after table
  and references [#583](https://github.com/flashinfer-ai/flashinfer/pull/583)
  for the earlier [single-layer benchmark](https://github.com/flashinfer-ai/flashinfer/blob/e15f7c984bc4152c0b65cfec916ace37c98668cd/benchmarks/bench_append_paged_kv_cache.py).
  The measured region in the merge follows a conversion to a token-to-batch
  map and positions. It estimates a stack by multiplication. Compare the
  two real Git dispatchers (first parent to merge) with the committed
  conversion helpers, FP16, NHD pages, default FP16/head/page settings
  and all 16 tuples. Keep their four model names for layer count and geometry.
  These are **cache writes**, with no neural network layers in this benchmark.
* [#3524](https://github.com/flashinfer-ai/flashinfer/pull/3524) changes the
  number of values per thread in the MLA write. Use all three published
  BF16 token counts, compressed width 512 and kpe width 64, 64 slots/page.
  Use one request with a continuous mapping since no batch geometry is
  given. Old and new both take precomputed arrays, unlike #588. The API
  and dtype code under test are unchanged except for the merge.
* append_design.py defines every case. Include additional token counts
  around page and SM-count boundaries, matched totals of 128 with different
  request mixtures, a prefix of 127 tokens, and 16/64 slots per page.
  Use contiguous page maps for the complete public grid and random page
  permutations for prefix cases. Keep the order and number of tokens fixed
  in comparisons. The API test invokes the actual page.cu dispatcher via
  PyTorch (#588) or an isolated TVM FFI binding (#3524). Reuse preallocated
  buffers. No profiler or nvtx wrapper. Compare the upstream-style default
  Triton timer (mean in this version) with evicted and repeated graph replay.
  For #3524 there is no published timer to replicate here.
* For #588, time an isolated call with already prepared indices, with the
  conversion from supplied sequence lengths, and with both sequence length
  calculation and conversion. Use the old interface (append pointers) as
  baseline in all three cases. Do not add work if a scheduler already has
  the needed representations. For each of the four simulated stacks, time
  the whole chain on unique input and output buffers per layer at the four
  named settings in STACK. Include old, prepared, shared conversion once,
  and full conversion every layer. This is a model-shaped operation trace,
  never a full model estimate. Test the multiplication approximation separately.
* Verify **all** visible cache entries against a scatter of the same inputs
  at the exact physical page addresses, including sentinel values in every
  unwritten slot. Check the conversion separately. Reset for verification
  but overwrite in the timed region. For #588 API use the published capacity
  of 256000 slots. Compact allocation for stacks and MLA plus an untouched
  page. Use identical inputs within a paired experiment. Three independent
  processes, one input per setting per process. Warm captures, 31 paired
  graph blocks, 256 MiB preparation and repeat, A/A. The additional tests
  do not alter the grid decision. Record geometric speedup and worst ratio
  under the entire published gate per PR and regime. Require at least 1.1
  with all latency ratios <=1.2. For a held-out loss require lower endpoint
  >1.20 on the same case in both validation runs. Retain the 2 us floor and
  A/A diagnostic separately. Interpret small effects cautiously. Use API
  results for the developer-grid comparison and graph results for attribution.
* For single layers add 31 paired direct blocks after the 256 MiB fill,
  with identical capture-independent buffers and calls as the default
  Triton estimators, to check whether a reported mean is robust. Analyze
  each timer separately. Stacks also include one conversion per stack
  given known sequence lengths. Verify each captured operation again
  after the timings.
