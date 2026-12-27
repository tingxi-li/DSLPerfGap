# M. LMDeploy paired changes

This is a follow-up in a separate framework, with a single author account.
The six operator types provide implementation diversity. Two RMSNorm
changes and two expert routing changes share code within their respective
lineages. Treat these as eight changes in six paths, with one project
cluster. No performance outcome was used to select or exclude a change.

## Frame and provenance

The source is [InternLM/lmdeploy](https://github.com/InternLM/lmdeploy).
Follow the first parent from [the pinned revision](https://github.com/InternLM/lmdeploy/commit/c0bdd4ca5e0ea25f872e9933db8a83a06b14d528).
Of 2246 first-parent commits, 202 touched lmdeploy/pytorch/kernels/.
A case-insensitive subject search for words beginning with optim, speed,
perf, faster, acceler or improv yields [44 records](lm_frame.csv).
Check each matched number against its merged PR and landing SHA.
The pinned snapshot uses the public PR account, merge timestamp and hash
of the body. The search is limited to titles and this path.

Choose a contiguous interval from April 2025 through April 2026 after
source inspection. It covers the two lineages and avoids most legacy
launch APIs. Ten changes land in the interval. Exclude distributed expert
parallelism and FP8 MoE from this single-A100 study. Bind one target
operation in each other change. Each [pair](lm_pairs.csv) includes the
first parent, landing, file SHA-256 values and links to both source
versions and to the landing's tests. PR acceptance is verified. No
statement about prior CI results or prior deployment follows.

The [adapter](lm_extract.py) makes private Python modules on disk.
Keep both RMSNorm, sampling and cache writing sources as they were
landed. Retain the device-properties helper through its return, omitting
unrelated hardware detection. For both attention modules substitute a
standard logger. For routing, retain just the sort and offset routines,
their kernels, the final alias and the active empty metadata helper of
the historical Triton utility on this stack. Compare the syntax trees of
every retained operator function against the pinned originals. Check
all [derived hashes](lm_modules.csv) before loading. The binaries arise
from the same local Triton installation in both arms.

## Evidence and targets

Use a development proxy aligned with the intended change. Evaluate a
separate repository menu from each landing, regardless of proxy outcome.
Neither is evidence that the author timed that exact input before merge.
See [the complete grid](lm_grid.csv) for all sizes, types and provenance.

- [3356](https://github.com/InternLM/lmdeploy/pull/3356) replaces a sort
  and per-expert scans with a mask and cumulative sum. Time just the
  routing helper for a 4096-token prefill, 64 experts and six choices.
- [3465](https://github.com/InternLM/lmdeploy/pull/3465) changes the SM80
  prefill configuration. Use a 4096-token causal request with eight query
  heads and two KV heads of width 128.
- [3510](https://github.com/InternLM/lmdeploy/pull/3510) replaces a fixed
  four-way split by a batch- and SM-dependent choice. Time one decode at
  a total length of 32768 with 16 query and eight KV heads of width 128.
- [3814](https://github.com/InternLM/lmdeploy/pull/3814) targets RMSNorm
  of length 128. Use the first such FP16 example in the source's timing
  block, 992 rows. The PR images alone cannot establish the row count.
- [4056](https://github.com/InternLM/lmdeploy/pull/4056) changes sampling
  from an eight-row block to a warp per row with an early match. Use 64
  sorted distributions of support one in 32768 candidate slots.
- [4140](https://github.com/InternLM/lmdeploy/pull/4140) changes parallelism
  of quantized KV writes. Time one contiguous 4096-token INT8 insertion,
  eight heads and width 128 with a page size of 16.
- [4153](https://github.com/InternLM/lmdeploy/pull/4153) targets the copy
  after splitting fused QKV in [Qwen3](https://github.com/InternLM/lmdeploy/blob/3d7d2d8c0/lmdeploy/pytorch/models/qwen3.py).
  Use BF16 Q at 4096 tokens with the [checkpoint's](score_path_models.csv)
  16 Q and eight KV heads of width 128.
- [4529](https://github.com/InternLM/lmdeploy/pull/4529) replaces the
  intermediate mask with an atomic method. Use 4096 tokens, 256 experts
  and eight choices. Validate per-expert assignments up to permutation.

The two source timing menus contain the four RMSNorm sizes in each file.
The others use dimensions from the routing tests, the dense flash attention
test, unquantized paged decoding test, one-hot sampler tests or quantized
cache tests. Recreate the operator workloads with fresh values and
independent references. Sampling fixtures have an interior one-hot entry
despite a documented descending-order condition. Keep them identifiable
as out-of-contract checks and exclude them from any inference about valid
inputs. Every primary and held sampling workload is sorted. All other
non-timing fixtures are correctness examples. Wall times printed by
the historical source are never reused.
