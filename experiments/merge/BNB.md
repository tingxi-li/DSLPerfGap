# External model check with original Python dispatch

Two separate interventions. [bitsandbytes #1746](https://github.com/bitsandbytes-foundation/bitsandbytes/pull/1746)
is in REPLICATION.md. [#1949](https://github.com/bitsandbytes-foundation/bitsandbytes/pull/1949)
was visible while reading the unmatched titles. The latter contains an
inference dispatcher with thresholds calibrated on several GPUs including
A100. It is a deliberately chosen external model case and contributes zero
changes to the search estimate. The published performance claims are known.
The model and operator measurements on this stack are unknown at design time.

* Use the complete NVIDIA libraries, built from the merge and its first
  parent by bnb_build.py. Disambiguate only the Python import and
  torch.library namespaces, so both live in the same process. Verify the
  loaded libraries and binary digests. Quantize the same FP16 pretrained
  matrices separately in both packages, NF4 with blocksize 64 and FP32
  scales. Require exact agreement on codes, scales, codebook and reconstructed
  matrices. Pass the packed weights in the orientation used by each checkout's
  Linear4bit. Invoke its original matmul_4bit including dispatchers. Count
  actual native calls in a separate untimed pass to verify which path runs.
* Replace every attention and MLP projection (seven per decoder block).
  Ignore the language-model head. Use TinyLlama and Qwen2.5-0.5B for both
  changes, also Qwen3-0.6B and SmolLM2-1.7B on #1949. For both, use a cached
  decode of 1, 2, 4, 5, 16, 32 and 64 tokens in parallel and prefill with
  128 and 512 tokens. This tests the GEMV and custom dispatcher thresholds
  and the deployed balance of different projections. Use disjoint documents
  and windows following LM.md. A cached step holds all 128 prefix positions
  from the all-old quantized model fixed, updates only the final entry.
* Group projections by input shape, stride, weight dimensions and presence
  of bias. Measure one representative real activation per group per request
  alongside the full graph. Include all-old, a second all-old (A/A), first
  site, quarter, half and all. Count how many sites are actually dispatched
  to custom code. Three independent processes, six batches per process.
  Use SITES.md for validation intervals, 31 blocks at a local projection,
  11 at the complete model. Add separately synchronized eager wall timing
  (seven paired blocks, A/A, all-old and all-new) at rows 1, 4, 16 and 128,
  excluding weight preparation, cache priming and instrumentation.
* For #1746 require identical outputs across the two implementations. For
  #1949 use finite relative L2 <= .005 at each projection and <= .02 at
  logits, report exactness, stricter checks and top-1 independently. Also
  compare with explicit linear on the reconstructed weights and with a
  full FP16 model on its own prefix. These are different reference questions.
  Never use drift from FP16 to justify accuracy of the code change.
* Freeze decisions from pass 0 only. Predict all-site latency changes with
  the same budget rules as SITES.md. Also test an actual *selective*
  intervention. Among two signatures chosen by aggregate matrix size
  (count times weight elements) or among all signatures, switch all sites
  of each signature with valid outputs, >=1.05 local speedup and >=1 us
  median savings after scratch fill. Use exactly those signatures in both
  validation processes. No decision from those processes can affect a plan.
  Compare with all-old and all-new, including negative results. Treat as
  a case study of the risk of making decisions from isolated tests.
