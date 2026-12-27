# Cumulative latency of one request

Exploratory extension of CACHE.md. We saw the original pilot, the #16828
operator results and the first single-forward outcomes in SmolLM2 and
Qwen2.5-3B. A measured gain from a suffix with an existing history need
not be a gain on the prompt of a new request. Test this directly. One
change, zero additional PRs. The V1 Triton backend is an explicit choice
on this device in both the [parent](https://github.com/vllm-project/vllm/blob/de906b95f9d0b9669da902785a9012ac96edd578/vllm/platforms/cuda.py)
and [merge](https://github.com/vllm-project/vllm/blob/2f925e5777cce9d574292bb6c91ff9f92de3fe62/vllm/platforms/cuda.py#L212-L223).
The CUDA selector also has a default Flash Attention path on A100.

* Use all four ATTENTION.md models, FP16, batch one. In each of three
  processes per model use six new Multi-News documents (sorted eligible
  documents starting at 56+8*run, at least 2080 tokens). Pair both lengths
  on a document. Start with a full prompt of 512 or 2048 tokens and feed
  32 subsequent tokens one by one. Include actual writes and reads in the
  original parent or merged cache layout. Use each version for every layer.
  Grow the cache after every step. No native prefix is injected. Use a
  page size of 32 with static consecutive slots and a device-resident
  sequence length. Use the allocated length as the one-token upper bound.
* Primary contrast uses identical tokens throughout, teacher-forced from
  the same document, CUDA graphs for prompt and step. Include argmax after
  every forward so output work is held fixed. Compare also with freely
  continuing greedy argmax for exactly 32 steps, ignoring EOS. Record the
  first divergence of choices. Once a token differs, trajectories can use
  different inputs. This is a latency sensitivity check, never a quality
  claim. For two 8:1 GQA models (TinyLlama and Qwen2.5-3B) add the same
  teacher-forced loop in eager mode including the Python adapter.
* Validate every step once per arm on every matched request. Compute native
  dense SDPA logits with a growing cache. Retain maximum per-step relative
  L2 and .005 limit per CACHE.md, exactness and argmax matches separately.
  Refill unused slots with a different finite sentinel before the duplicate
  old run. Require identical old and duplicate-old outputs. Require finite
  greedy logits, agreement through the same-prefix portion under the same
  criterion, and identical greedy choices for duplicate-old. Never repair
  a failed request or replace it by a better one.
* Three arms (old, independent duplicate old, new) in random order in
  seven paired blocks. Record cumulative GPU event times through prefill
  and after 1, 2, 4, 8, 16, 32 extra forwards. Also record decode alone
  and synchronized full-request wall time. Include device token and length
  updates, no intermediate forced synchronization in the graph loop.
  Exclude loading, tokenization, allocation of cache storage, queueing in
  a server, compilation and capture. No multi-request throughput claim.
* Use held-out intervals and A/A from SITES.md. Compare prompt, decode and
  total separately. Require opposite material signs on prompt and total
  for reversal. Checkpoints give discrete observations, not a precise
  crossover. Do not infer application prevalence from these request lengths.
