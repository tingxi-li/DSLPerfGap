# Is the multi-token change sensitive to the previous launch geometry?

Exploratory controls after seeing the large change on Qwen2.5-3B in the
first process of ATTENTION.md. The prefix path uses 128 rows per CTA,
64 keys per request tile, four warps and a fourfold unroll hint for
the cache loop in [the historical code](https://github.com/vllm-project/vllm/blob/de906b95f9d0b9669da902785a9012ac96edd578/vllm/attention/ops/prefix_prefill.py#L844-L900).
Earlier Triton caches included high static register and stack counts.
Which signature incurred a particular static cost, and the effect of each
forced change, were unknown. This is still one previously counted change.

* Use committed kernels and wrappers from CACHE.md. Test FP16 with aligned
  consecutive 32-token pages. Single batch and 6 fixed (query heads, KV
  heads) pairs crossing 16/32 heads and 1/2/8 query heads per KV head.
  Cross head dimension 64 or 128, 512 or 2048 total positions and 1, 2 or
  128 suffix positions. Reuse a common maximum-size input across geometry
  probes, taking trailing suffixes at a fixed total length and contiguous
  prefixes in feature width. Generate independent normal Q, K and V.
  Require both historical results and all interventions to agree with a
  separate dense FP32 causal reference at relative L2 <=.002. Record exact
  matches to each parent and the stronger .001 criterion.
* Test old and new, A/A, V-only changes inside old and new. Determine which
  compiled kernels actually launch during an untimed invocation. Record
  compiled resource metadata and static machine instructions for the exact
  launch signature via the JIT object and cuobjdump. Do not infer executed
  instruction counts, cache hit rates, dynamic spills, bandwidth or achieved
  occupancy. Hardware counters are unavailable.
* On each input substitute a single launch keyword or a named combination
  inside the old prefill wrapper. Retain the same kernel, masking, layout
  and later decode launch. Vary only cache unroll from 4 to 1 or 2, warps
  from 4 to 8, or query tile height from 128 to 64, 32 or 16. Also try 64
  rows with unroll 1. The grid remains a function of the launch geometry.
  On single-token requests the guard skips prefill. Preserve that control.
  Two preparations, paired graphs, 31 blocks, three independent processes.
* Apply just the original, unroll 1, tile height 64, 64 with unroll 1 and
  new paths (including the old-V hybrid) to Qwen2.5-3B and TinyLlama,
  two head widths at 8:1, 2048 tokens and all three suffix lengths.
  Use the exact requests, validation procedure and committed cache writes
  in CACHE.md. Include A/A and matched all-old, repeat the whole-model
  measurement with all layers switched, retain finite relative L2 <= .005
  against native SDPA, and report exact and top-1 separately. Use a 1%
  effect threshold and clustered intervals per SITES.md. The matched
  model control estimates sensitivity to a particular baseline choice,
  not whether developers ought to have compared to an uncommitted version.
