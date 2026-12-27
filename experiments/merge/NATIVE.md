# Validation on whole reported grids and sequential CUDA changes

This follow-up uses merged Git implementations and direct public dimensions,
selected *after* inspecting the first 60 PRs. Keep it separate. It adds five
distinct changes and one fidelity test (#20331 was already included). Two
pairs share a lineage each. No population inference. Published timings and
known cliffs were visible, as were earlier pilot results. Actual timings for
the new code and this matrix on this stack were unavailable.

* vLLM [#19233](https://github.com/vllm-project/vllm/pull/19233) and
  [#20331](https://github.com/vllm-project/vllm/pull/20331). Consecutive
  vectorization changes along the dynamic symmetric activation INT8 path.
  Use the actual Git dispatchers to verify the released extraction. Test
  width 4096 from the named Llama configuration and a large token count from
  the first PR's GEMM test. It is a deployment proxy for both PRs. Neither
  before/after comparison reproduces the serving setup.
* vLLM [#56478](https://github.com/vllm-project/vllm/pull/56478) and
  [#55330](https://github.com/vllm-project/vllm/pull/55330). The former
  documents a performance cliff, the latter a register path. Check the
  four public H100 dimensions of the first with INT8 in place of FP8 and
  the five public BF16-to-INT8 examples of the second. Restrict to contiguous
  activations with uncompressed, row-major FP32 scales and group size 128
  except for a size-64 control. A different type can be useful for isolating
  launch geometry, but is not a reproduction of FP8.
* vLLM [#63590](https://github.com/vllm-project/vllm/pull/63590) changed
  the FP16 output store for packed AWQ weights. Use all four Llama projection
  dimensions, group size 128, default block geometry. Evaluate real weights
  and the invocation guard in an independent model experiment.
* SGLang [#25775](https://github.com/sgl-project/sglang/pull/25775) changed
  routing for 512 experts. Include all 13 public token counts for BF16 with
  top-10, the wrapper default of no renormalization, no cap and no bias.
  Avoid ambiguous ties by assigning distinct top scores at random locations.
* In native_inputs.csv documented identifies the *gate*, including the two
  explicitly identified proxies. Keep the 12 additional inputs for each PR
  independent of the gate. Use the gate set in fixed order first, then the
  12 queries in randomized order. Use the measurement and correctness checks
  from HISTORY.md, including 10 blocks per workload and 31 timing blocks per
  process. Generate normal activations, random INT4 nibbles and offsets,
  positive FP16 scales. Check quantized values or indices exactly, all outputs
  against separate PyTorch formulas and each other. Keep invalid comparisons.
* Use the whole-gate rule in COHORT.md, geometric speedup >=1.10 and worst
  ratio <=1.20. Use r0 for eligibility and require r1 and r2 independently for
  repeatability. Confirm a held-out regression only if the same query's lower
  endpoint is >1.20 in both validation processes. Apply the same absolute and
  multiplicity sensitivities. Keep partial grids separate. Use the previous
  strategies as a descriptive replay only, with the largest documented
  work proxy supplying the initial stratum. This is external to the original
  actual-order sample and excludes the repeated #20331 in new-PR summaries.
* All twelve translation units use the pinned stack in COHORT.md. The
  dynamic and routing modules retain their public torch entry points.
  For newer stable-ABI code, keep the relevant CUDA kernel text, grid and
  calls. Replace host tensor/guard types, dispatch macros, includes and
  allocator spellings with their PyTorch 2.8 counterparts, compiling
  only unpacked INT8 or FP16 dequantization, as recorded in native_build.py.
  Do not change the compiler or bypass device checks to get a timing.
  Compare source and binary hashes across any repeated builds.
