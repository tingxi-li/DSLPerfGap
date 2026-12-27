# Test the #16828 attribution with committed cache updates

The pilot's single-token result and the three-pass confirmation for the
released task were available. This is one previously observed change. It
adds zero PRs. Revisit the read-only and model results using the **committed**
[first-parent backend](https://github.com/vllm-project/vllm/blob/de906b95f9d0b9669da902785a9012ac96edd578/vllm/v1/attention/backends/triton_attn.py)
and [merged backend](https://github.com/vllm-project/vllm/blob/2f925e5777cce9d574292bb6c91ff9f92de3fe62/vllm/v1/attention/backends/triton_attn.py)
plus real CUDA cache writes.

* Keep the Git attention kernels and dispatchers, the V1 forward method,
  the previous cache split/write code, both unchanged CUDA launchers and
  cache writers. Supply packages, metadata and an NVIDIA platform shim.
  Disable unrelated optional features. CPU preparation and scheduling are
  outside timing. Restrict to the standard, no-window non-FP8 paths. For
  mixed layouts only, change one target address in the old writer for K or V.
  Use zero-copy views over the original buffers. These hybrid versions are
  explanatory interventions. Do not count them as upstream implementations.
* The small factorial design repeats PAGED.md with its two fixed total
  length vectors, four query vectors, two head ratios and identical logical
  histories. Use generated BF16 inputs, disjoint physical page mappings,
  FP32 dense reference, exact suffix poison/write/readback, and old A/A.
  Compare both fused-in-the-backend operations (cache write then read),
  the read alone, and the write alone. Read and combined outputs within the
  same algorithm must match exactly and reach relative L2 <=.005 against
  dense. Record the stricter .002 criterion separately.
* At (1,1,1), set only the upper bound on query length to 2. This invokes
  the old prefill path, whose skip condition makes every row return early.
  The new algorithm gets the same upper bound as a negative control.
  Compare that effect with the real (1,1,2) transition. This separates the
  cost of the extra launch from the cost and scheduling of actual computation.
  Paired 31 randomized graph blocks per regime. Three fresh processes.
* On all four pretrained models and the same 24 settings, use ATTENTION.md
  and the same 18 requests per setting, replacing the read and update paths
  only. Verify all caches and compare logits and operator results to native
  attention per request. This is a matched sensitivity test. Do not treat
  either model runs or microbenchmarks as independent PR evidence.
* Applying a change to the entire modeled forward does not replicate service
  throughput. The server may execute the wrapper eagerly. Graph replay is a
  device steady-state measurement. Include the extraction and simulated
  copies in the comparison to test dependence on implementation fidelity.
