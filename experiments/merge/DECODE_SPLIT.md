# M2d. Why can a longer split reduction hurt short decoding?

This is an explanatory study of [LMDeploy #3510](https://github.com/InternLM/lmdeploy/pull/3510).
The M and [M2b](BACKEND.md) screens and [U2](MIX_DECODE.md) process
zero were available. These measurements do not define any new PR or
alter RQ1, the deployment labels or prior workload choices. No hardware
counters. Use the same A100 toolchain, real first-layer input tensors
and 15 VCSum documents in M2b. Keep Qwen2.5-0.5B and Qwen3-0.6B separate.

## Read the algorithm before changing it

The [merged partitioner](https://github.com/InternLM/lmdeploy/blob/84507b76f0728dc61cf44e5b7aabb60707f379da/lmdeploy/pytorch/kernels/cuda/pagedattention.py#L504-L516)
sets S from device size, head grid and batch size. In particular it does
not use the sequence length. The [parent](https://github.com/InternLM/lmdeploy/blob/6bddb1c342d79c7ac227b60cb7250b79bd58f371/lmdeploy/pytorch/kernels/cuda/pagedattention.py)
sets S=4. On these two models the new value is 64. Batch one, query one,
no sliding window, 64 tokens per page, separate K and V, FP16 and no
quantization. P=ceil(length/64) pages. The first implementation stage
launches S programs per KV head. The [loop](https://github.com/InternLM/lmdeploy/blob/84507b76f0728dc61cf44e5b7aabb60707f379da/lmdeploy/pytorch/kernels/cuda/pagedattention.py#L129-L145)
gives each a contiguous range of at most W=ceil(P/S) pages, so
ceil(P/W) programs process data. Others can still do work. They write
two neutral scalar fields (maximum −infinity and exponential sum zero)
per query head. The [second stage](https://github.com/InternLM/lmdeploy/blob/84507b76f0728dc61cf44e5b7aabb60707f379da/lmdeploy/pytorch/kernels/cuda/pagedattention.py#L430-L476)
reads the fields, masks out inactive accumulators and reduces S terms.

Time precisely these **two** kernels together. Keep the last-token write
outside the interval so both versions see an already materialized cache.
Retain calls to the historical paged attention function on the original
model's first-layer tensors and record its actual two Triton launches.
Capture these same launches together in a graph. Preserve kernel bodies,
inputs, masking and parameters. Keep the two attention stages together
throughout the factorial comparison. No subtraction of two clocks.

## Interventions

* S=4 in the original parent and in the merged code with the selector
  fixed at four. S=64 by the actual merged default and S=8,16,32 in the
  merged code by changing only the selector. Also capture an independent
  graph of each historical endpoint on exactly the same addresses.
* Lengths 64, 65, 128, 255, 256, 257, 512, 1024, 2048, 4096, 4097, 9216.
  Seven lengths are the original active M2b decode points. Verify their
  exact first-layer inputs, prefix, request IDs and outputs against M2b.
  Examine the first case where W exceeds one for S=4 and S=64. These
  are additional lengths on existing documents, not new prompts.
* When P≤4, both old and new give one page to each active program.
  Run a two-factor intervention on the **merged S=64**. First launch
  either 4 or 64 programs on the partition axis while the compiled
  assignment still uses S=64. Independently, reduce only the first 4
  or all 64 terms. Keep the workspace and head pitch for 64 in all four
  combinations, and the same query, output and workspace pointers.
  With four programs and a 64-term reduction, preinitialize the unused
  metadata to neutral values outside timing. No active pages are lost.
  The cost of preparing these values is excluded. These are causal
  controls, not proposed deployable replacements.
* Check every active accumulator is finite, active weights positive
  and unused metadata neutral. Poison inactive value regions and check
  guards, input hashes, prefix, output checks and sequential graph
  results before and after timing. Require final outputs to match the
  corresponding direct calculation, the duplicate to agree exactly,
  the merged S=4 to equal the parent and the factorial variants to equal
  the 64-term output. Compare historical endpoints and intermediate S
  to stock SDPA and parent at the M2b relative L2 limit of .002. Retain
  exclusions. Match graph launch dimensions, thread counts and shared-memory
  sizes. The controls are not used to establish equivalence
  of whole generated sequences.

## Timing and reporting

Use an untimed first-request preflight and three measured fresh processes.
Use the same five requests per process at all lengths, shuffled as in M2b.
Use 31 randomized blocks, each sweeping 256 MiB before each condition
and then executing the matching graph once immediately before the timer.
Time a single graph launch with either 16 serial copies (primary, time per
copy) or one copy (diagnostic), using the validated child graph mechanism
in [Q](CHAIN.md). Randomize both arms and the order of replication
conditions. This warm setting probes repeated use. It does not replace
the single invocation after a pressure sweep or the end-to-end results.

For S=4 vs S=64 show new/old and paired absolute differences per copy.
For P≤4 estimate four conditional differences in microseconds. At each
reduction width compare the 64-program with the 4-program grid. At each
grid compare the 64-term with the 4-term reduction. Positive means that
the wider choice costs more. Also report the difference of the two
grid effects computed within each block and the original 64/64 versus
4/4 contrast under fixed physical layout. The changes need not add.
Compute medians over blocks and then over documents per process, the
average point in the last two processes, and min to max over **all**
ten confirming document medians including endpoint duplicate choices.
No independence across lengths, no population confidence claim. Count
an effect only if the whole envelope excludes zero. Show a separate
0.5 μs sensitivity, and record duplicate drift for both historical
endpoints. A process with median duplicate drift both greater than a
factor of 1.05 and at least 0.5 μs disqualifies timing classification.
No estimated component share of the full forward or occupancy claim.
