# Are token counts enough to choose an MoE path?

Two deliberately selected changes along one unquantized BF16 Triton path.
The search for fixes included the term regression in first-parent titles.
[#39016](https://github.com/vllm-project/vllm/pull/39016) links to the
[earlier optimization](https://github.com/vllm-project/vllm/pull/29354)
and a [refactor](https://github.com/vllm-project/vllm/pull/36286).
Use first parent to merge for the two latency changes. No inference about
the intermediate refactor, server backend selection, H100 or B200. The
public benchmarks are known. No A100 result was available for these
pairs at design. No addition to previous denominators or fitting of rules.
Keep this lineage together and separate from the INT4 study.

## Execution

* Use actual original functions, fused_experts_impl for #29354 and the
  TritonExperts.apply method on the modular path for #39016. Extract with
  AST, supply unquantized configuration, platform, module and operator
  registrations. Satisfy two torch/headeronly/util includes of the later
  activation source with PyTorch 2.8 c10/util headers. Build each checkout's
  actual CUDA activation, alignment, sum and #29354 routing kernels. No
  expert parallelism, tuned configuration override, batch invariance, or
  quantization. One rank. No communication. Use inference mode.
* Dimensions come from public configs for
  [Maverick](https://huggingface.co/unsloth/Llama-4-Maverick-17B-128E-Instruct/blob/main/config.json),
  [R1](https://huggingface.co/deepseek-ai/DeepSeek-R1/blob/main/config.json),
  [Coder](https://huggingface.co/Qwen/Qwen3-Coder-480B-A35B-Instruct-FP8/blob/main/config.json),
  [GPT-OSS](https://huggingface.co/openai/gpt-oss-120b/blob/main/config.json)
  and [Nemotron](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16/blob/main/config.json).
  Use TP degrees from #29354 and TP=1 for the #39016 shape. The first
  four follow the upstream benchmark's unquantized geometry path even
  when the serving model uses a different activation, quantization, top-k
  or expert selection method. Include two small real model geometries.

## Benchmark audit of #29354

* All 25 reported geometries from the
  [test script](https://github.com/vllm-project/vllm/blob/a4d5d663e295e3b90a515c79df74048bc715e804/benchmarks/kernels/benchmark_moe.py#L86-L242).
  Normal BF16 activations and unscaled weights, FP32 normal gates. Use
  original fused top-k with renormalization. Test 10 successive inplace
  applications on the same buffer, inspect finiteness and overwrite. The
  checkout permits inplace on torch 2.8 (utils.disable_inplace). Do not
  report speed on invalid traces or infer a problem with serving.
* Independently use an out-of-place call so the measured input is stable.
  Match the benchmark timing shape, 10 calls per graph, 5 warm replays,
  100 fresh routing inputs with 1 replay per input. Report both mean and
  paired ratios. Interleave arms and A/A. Require exact old/new results
  on all 100 outputs, finite logits, route consistency, and relative L2
  <=.02 vs PyTorch for the first case of each process. Also check
  top-k values against the softmax oracle and scores at the selected IDs.
  This is a benchmark sensitivity, without end-to-end serving claims.
  Record the 1.1/1.2 whole-grid gate. Also preselect the M=1 Maverick
  case for a single-input decision, reflecting the declared targeted
  low-token optimization. Report all repeats.

## Controlled distribution and execution path

* Hold x, weights, nonzero top-k scores and row order fixed while changing
  which experts are active. Hold geometry across both revisions, including
  token counts immediately on either side of each direct-path cutoff.
  The grouped implementation sorts/pads by expert and uses full tiles.
  The direct implementation feeds a single routed token per tile. Predict
  that more repetition will reduce grouped work relative to direct at
  fixed M on at least one grid. Do not count predicted tiles as profiling.
* See moe_design.py. For each M sample IID choices, independent across
  tokens and distinct within a token. Then assign cyclically to P disjoint
  groups of k experts, P in {1,2,4,M} capped at M, so sharing is controlled.
  Use a random relabeling of experts. Repeat cyclic extremes at the cutoff
  with equal weights at distinct addresses for the same rank. With tied
  weights, the mathematical answer for P=1 and P=M should be invariant.
  Record and test exact equality for that control. Use random normal
  weights divided by sqrt of the input width of each projection.
* Time **expert computation** with routing already supplied to both
  revisions. Include both Git versions and both forced versions of the
  changed path. Force by substituting a Boolean only at the size check.
  Log actual token and padded counts feeding both launches and CUDA
  graph node types. Check expected path, group count and tiles vs actual
  padding. Compare with PyTorch evaluating each selected expert separately
  in FP32. Keep relative L2, strict pair equality, finite and maximum
  errors. Require relative L2 <=.02, same shape/dtype and all paths exactly
  equal. Retain every failed check. Count inferences on valid pairs only.
* Three independent processes, 31 paired randomized graph blocks after
  scratch or immediate repeat, including A/A. Preserve one realization
  per cell per process for the controlled test. Require lower endpoint
  >1.20 for loss or upper <=1/1.10 for gain on the same point in both
  validation processes. Include +2 us, A/A and tied-weight sensitivities.
  Keep public and synthetic gates separate. Do not reuse these controls
  to determine the RQ1 primary denominator.
