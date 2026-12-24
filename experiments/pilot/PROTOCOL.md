# A100 pilot protocol

Written 2026-12-24 before collecting timed results. This is an exploratory protocol,
not an independently registered hypothesis test. The historical suite guided case
selection. The large embedding launch failure was checked separately during setup.

## Single-call-site decision

Use pre-trained [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct)
at 128, 512, 2048, 4096 and 8192 tokens. Replicate at 128, 512 and 2048 on
[TinyLlama-1.1B-Chat](https://huggingface.co/TinyLlama/TinyLlama-1.1B-Chat-v1.0).
Use batch 1, FP16 weights and activations, TF32 and FP16 reduced-precision
GEMM reductions disabled, SDPA causal prefill, no past or KV cache, logits at
the final token. Use identical requests within a comparison. Draw unpadded
summarization prompts from distinct [LongBench GovReport](https://huggingface.co/datasets/THUDM/LongBench)
documents with sufficient context. Fix document selection and token prefixes
across lengths, keep disjoint sets of 8 selection and 16 test documents per
run, and repeat in a fresh process on 24 other documents. Different lengths,
models and sites are correlated. No traffic representativeness is assumed.

* Replace one middle layer's SwiGLU at a time. Keep the two upstream linear
  projections, output projection, normalization and residual. Both inputs are
  separate contiguous tensors in these models. Adapt the activation entry
  points to that ABI. Track the packed suite implementation separately.
* Replace the input embedding lookup (valid int64 IDs, equivalent to row
  index_select) with alternatives including direct gather and the incumbent.
  Time embedding through the first decoder layer for module selection. Test
  uniform random, original and permuted real IDs, constant zero as a limit,
  and the effect of touching 256 MiB before launch. Run the repaired masked
  embedding implementation on the paper shape as a separate API check.
* Compare random isolated, captured real isolated and in-module selection
  at fixed shape and candidate set. Replay contiguous captured tensors with
  original dtype and strides. Compare CUDA Graph replays using CUDA events
  on one stream, excluding input copy, graph construction and checks.
  For each request, interleave candidates in random order in repeated
  blocks, with warm-up. Report timing and setup cost separately. A second
  capture of the incumbent (A/A) measures the noise floor. Audit that the
  candidate and baseline produce finite outputs of the same shape and
  dtype, compare gather exactly and require relative L2 <= 0.002 on
  activations and <= 0.005 on final logits vs stock. Track max absolute
  error, strict allclose and top-1 agreement separately. Use only selection
  checks for choosing. A failed held-out check invalidates the deployment,
  without picking a substitute from held-out data.
* Select the fastest eligible implementation by median per-request time
  (within request use median across blocks), prefer the incumbent on exact
  ties. Also inspect a 1.10x admission threshold. Evaluate **all** candidates
  in full forwards on untouched requests. No aggregate speedup inferred by
  multiplying the isolated result by the number of layers. Report the
  held-out ratio to incumbent, regret relative to the best eligible measured
  candidate, and 95% percentile intervals by resampling paired requests.
  A rank change alone does not establish harm. Use a provisional 1% prefill
  latency budget, require the lower bound to exceed 1.01 and the A/A check
  to be within the budget in both runs. Also show 0.5% and 2% sensitivity.
  This is a practical pilot tolerance, not a user SLA. Intervals are
  descriptive, unadjusted for exploration across cases.

## Mechanism checks

* At the two paper linear_activation shapes reproduce the original paths
  (record explicit per-device settings). Check numerical error against a
  full-precision reference including the paper's FP16 x times RMS weight.
  Compare matched FP16 operands and FP32 accumulation, fixed intermediate
  rounding, separate vs fused Triton, eager, torch.compile and CUDA Graph
  replay. Include vs prepay weight layout conversion. Inspect actual GPU
  launch counts. Keep unmatched precision results separate.
* Rerun A100 log_softmax before/after, FP32 logsumexp and BF16 LayerNorm
  with a library baseline and explicit configs. Check the same inputs,
  vary fragment size or cache implementation, and record compiler resource
  use if available. Report actual clocks. No cross-device inference from
  mixing historical GH200 and new A100 timings.

## External check

Use the pinned [SWE-KERNEL-BENCH](https://github.com/IBM/swe-kernel-bench)
v0.1.1 task repository. Restrict to A100-compatible Triton targets with
PyTorch or Triton sources. Keep exclusions and PR identity. Use the released
workloads and correctness semantics. Before measuring the external matrix,
freeze a separate rule for selecting additional tests and the primary
baseline. Count changes rather than correlated workloads. Admission requires
1.10x source-case speedup. Confirm operator regressions with paired intervals
above 1.20 in two runs. Treat extracted tasks separately from model call
sites and from the published H100 timings. A small sample or absence of
harmful cases cannot validate a detector.
