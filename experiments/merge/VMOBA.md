# Do the two leading-axis reversals affect a real selector?

Exploratory application study following the confirmed #952 and #12859
reductions. These are two already counted changes. The choice of API and
operator pair followed the observed failing axes. The upstream code calls
ordinary ATen. Use the two pairs as controlled substitutions. No claim of
adoption by SGLang, deployment frequency or end-to-end video latency.

* Load the [Wan 2.1 1.3B transformer](https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B-Diffusers/tree/0fad780a534b6463e45facd96134c9f345acfa5b/transformer)
  in BF16. Use six fresh Gaussian noise latents per process, one per request,
  shape [1,16,4,64,64], timestep 999 and zero text features. Stop at the
  first self-attention after pretrained projections, normalization and RoPE,
  before cross-attention. No denoising step or image output. Reuse the
  same Q, K and V across chunkings and thresholds. Inputs approximate a
  first step only. The selected patch grid is 4 × 32 × 32 and 12 heads of
  dimension 128. It keeps H*S under 65,536 for the older kernel's grid.
* Invoke SGLang's [real chunking and routing code](https://github.com/sgl-project/sglang/blob/e5af336a468a79a041fceb286edbeea79764640d/python/sglang/multimodal_gen/csrc/attn/vmoba_attn/vmoba/vmoba.py)
  at 16, 32, 64, 128, 256 and 512 chunks. Use the query-head threshold path
  with its default .25 and a .90 sensitivity. Capture selector arguments
  before the call. Preserve strides including noncontiguous layouts. Check
  the shapes, result and monotone mask from the original function.
* Measure both isolated reductions on real Boolean and FP32 inputs, then the
  complete selection function, changing only the two method calls. Include
  original ATen, all-old twice, both single changes and both changes.
  Require exact agreement with untouched ATen. Instrument paths outside
  timing. Exclude QKV, chunk computation, attention itself and setup from
  selector costs. Keep functional failures, including unsupported geometry.
  Apply SITES.md 3 × 6 request protocol and graph statistics. Use 31 paired
  blocks per isolated condition with both preparations, 11 per selector.
  Report site and joint effects, never extrapolate a synthetic failure to
  the entire model.
