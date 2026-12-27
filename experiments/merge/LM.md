# Repeated projections and normalization in five decoder models

Use five real changes in two operator families. Use every setting for each
change. One selected full-model panel tests the transfer of performance
from a representative call to the immediately enclosing computation and
the complete forward. These changes partly share code or history. Keep
this study separate from admission statistics, and do not treat hundreds
of model or shape combinations as independent changes.

* Two FlashInfer dispatchers on either side of #4733 and #5614, the released
  vLLM #29512 SiLU and multiply kernels, and the released vLLM #26234 and
  #27931 RMSNorm kernels. For #4733, also test removing only the redundant
  scalar tail in the new path. Retain the caveat about overlapping writes
  in DISPATCH.md. No edits to upstream code in the primary contrast.
* Test TinyLlama 1.1B, Qwen2.5 0.5B and 3B Instruct, Qwen3 0.6B, SmolLM2
  1.7B. FP16 across models, aligned intermediate sizes 5632, 4864, 11008,
  3072 and 8192. The last model serves as a control at the documented aligned
  width of #4733. Use identical subwindows of 128, 512 and 2048 tokens during
  prefill, and batch 1, 16 and 64 on a cached last token with 128 past tokens.
  Use real tokenized Multi-News and GovReport requests respectively. Use
  six batches per setting per pass from disjoint document folds.
* For gated MLPs, concatenate the pretrained gate and up weights once,
  outside timing. Always project to the same packed output for old and new,
  including unreplaced sites. Time the isolated activation, the MLP and
  the full forward with original attention and readout. Verify against both
  the old pipeline and the unmodified pretrained model. For RMSNorm,
  replace the input and post-attention normalizations in every block and
  the final norm. Do not include Q and K head-wise normalizations. The local
  context includes the post-attention RMSNorm and the following native MLP.
* Capture the actual input to the middle layer in an old-path forward for
  each request. Measure a single invocation with 256 MiB prep and after
  immediate repetition. Include first-only, last-only, middle-only, first
  quarter, first half and all eligible sites in the forward, with identical
  old implementations at other sites. Include A/A. Native and packed
  projections may give different roundoff. Report accuracy and latency
  against the right baseline separately. No generated-token throughput.
* Require finite relative L2 <=.002 locally and <=.005 for logits relative
  to old for the timing contrast. Also report exact equality, strict .001
  elementwise checks, top-1 and the same thresholds against stock. Mark
  discrepancies explicitly. Do not treat tolerance as a generation quality
  claim. Three separate processes per setting, 21 isolated paired blocks,
  15 in the local context and 11 on complete forward graphs. Summaries and
  held-out 1% A/A rule follow SITES.md. Use a common all-old comparison.
