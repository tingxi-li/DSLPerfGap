# AWQ invocation-path validation

This case comes from the native-grid follow-up, vLLM
[#63590](https://github.com/vllm-project/vllm/pull/63590).
The public PR describes a difference between runtime paths. We test an
isolated branch in a controlled pretrained pipeline. The result cannot be
used as a claim about a typical deployment or about the default vLLM kernel.
Treat this as a separate, purposive test of the call-site reasoning.

* Use the public, packed 4-bit weights from Qwen2.5-Instruct at 0.5B, 1.5B,
  3B and Qwen3-4B, group size 128, zero points, FP16 scales. Run the
  dense network in FP16, converting the Qwen3 nonquantized BF16 parameters
  identically on both paths. Reconstruct the
  dense weights once with an independent PyTorch unpack operation. Check
  every output value against both Git dequantization kernels. Keep all seven
  projections per transformer block as separate contiguous matrices. Apply
  the same packing and stock HF attention, readout and KV handling to both
  arms. vLLM can fuse projections or route these layers elsewhere.
* Use the
  [AutoAWQLinearMethod.apply source](https://github.com/vllm-project/vllm/blob/5a215c27fd761158ba3120415eafe04a2ee5841a/vllm/model_executor/layers/quantization/auto_awq.py#L887-L913)
  common to the two Git revisions with the actual dequantization kernels.
  When applied to flattened activations, this method takes a dequantize and
  matmul route for at least 256 tokens or a local invariant flag, otherwise
  a fused AWQ GEMM. The latter is unchanged (assert identical sources) and
  uses the original split-K value of 8. Map stable-ABI calls to torch 2.8
  spellings as in NATIVE.md. The flag only controls this method. Neither the
  server-wide invariant mode nor a different matmul backend is enabled.
* For each model run a decode step on a 128-token prefix and prefill at 255,
  256, 257 and 1024 tokens with the method's default branch. Repeat one-token
  decode and 255-token prefill with the local flag set. Use 18 Multi-News
  prompts in three disjoint folds, reused across lengths. Use the dense
  interpretation of these same weights to initialize the static history,
  poisoning the final slot before replay checks. Measure the last-token
  logits. Keep the cost of obtaining initial histories outside timing.
* Trace every call, including the actual path and number of new launches
  at each deployment scope. Use one matrix per distinct shape, 31 paired
  blocks in both regimes. Its weights are static, so repeated measurements
  do not demonstrate input diversity. Measure the middle down projection
  with its true activations in 15 paired blocks and the full forward graph
  in 11 paired blocks. Compare the same old pipeline with an independent
  A/A, first and last only, the first quarter and half, and all projections.
  Demand bitwise equality against old. Record the difference from the
  independently unpacked dense pipeline separately. Arithmetic can differ
  between fused and separate GEMMs. The estimand is within a given path.
* Use the SITES.md inference and equal-count policies. First predict as if
  all potential projections executed the change, then account for whether
  the trace actually invoked the modified kernel. In the second case a
  bypass implies a prediction of zero and no dequantization microtest cost.
  This is a control for a known path guard. An improvement here is not
  sufficient to claim a new general testing algorithm. Report the absolute
  errors and compare active and bypass settings separately.
