# Does the compiler effect reach a real scoring call?

Exploratory follow-up, designed after seeing the compiler scan and before
timing this model. The [FP32 path in TRL](https://github.com/huggingface/trl/blob/v0.19.1/trl/trainer/utils.py#L1749-L1772)
selects logits and subtracts a per-row logsumexp. Implement these steps
inside teacher-forced next-token scoring. This is a workload inspired by
the caller. It does not estimate an entire training or generation step.

Use [SmolLM2-135M](https://huggingface.co/HuggingFaceTB/SmolLM2-135M).
Its 49,152 logits per row span 24 full 2,048-column chunks. Use the
pretrained model in FP16 with SDPA, batch 1, no KV cache. Cast all logits
to FP32 before scoring. Select the next document token at every position.
Use 128 and 2048 positions, with twelve other documents per process.
Use unmodified GovReport context from the unused portion of the training
eligibility list. No tuning on these documents. Interleave the kernels of
both compiler stacks, plus the source layout intervention under both
stacks, in a common driver. Use the same projection and matched output
arrays. Include torch.log_softmax followed by gather and torch.compile
of the selective operation as alternative implementations.

* Development uses random FP32 logits at each shape and a 1.10x speedup
  requirement over eager selective scoring. Preserve the current scorer,
  including a separate A/A capture. Test each fixed replacement on real
  logits only and inside end-to-end scoring. Repeat in a separate process
  on twelve new documents. Use the same 1% regression rule as in prefill.
  The two dimensions change sequence length only. Keep the model, score
  definition and input length fixed for each cross-compiler contrast.
* Check every FP32 token score against the direct selective reference with
  absolute tolerance 1e-4. Also measure error against full log_softmax.
  Track compilation separately. A clocked request uses one graph replay.
  Use 31 blocks on development and nine per request and phase on holdout.
* Check a separate nonaligned 50,304-column example (the Pythia vocabulary
  size) on synthetic inputs only. Inspect generated bounds checks before
  executing. Zero rows and constant -30 rows have a known logsumexp and
  expose zero filling of out-of-range elements. Never promote an invalid
  tail result using the aligned timings.
* The first off-device compilation showed that both versions use a guarded
  load with zero as its fallback. Add an explicit negative sentinel on
  the annotated variant before testing this boundary. Include a random
  row, the same row shifted by -30, and a normalizer computed in FP64.
* The old stack lowered even this explicit mask to the unmodified CUDA.
  In a separate follow-up, test three fixed variants over the same 15
  releases. Use the annotated kernel with its implicit fallback, with the
  explicit mask, and with the input padded to 51,200 columns using negative
  infinity in PyTorch. Include the actual padding in timing. Use the same
  four input distributions with FP64 reference and absolute tolerance 1e-4.
  Charge a failed numerical check to that combination even if it is fast.
