# M2a · LMDeploy prefill on SM80

Targeted follow-up on [#3465](https://github.com/InternLM/lmdeploy/pull/3465).
The title targets long context. The original study used an explicit
4096-token proxy. M process zero suggested that a gain there could change
to a loss at 64 tokens. This is a mechanism study and adds no new PR.
Keep M's [primary screen](LM_EXEC.md) unchanged.

## Controlled changes

Use M's parent and landed modules with the unmodified Triton device
program. The [historical code](https://github.com/InternLM/lmdeploy/blob/dccac60f1ec40c0a9cb2003962fd65abff3fc2b3/lmdeploy/pytorch/kernels/cuda/flashattention.py)
sets M=128 after capping at both endpoints for these head dimensions.
Intervene only at the Python SM8x configuration call. Use the true
endpoints for old, duplicate old and new. Independently verify actual
launch keywords, A100 grid and threads, stages, compiled binary digests and
resource metadata. No occupancy or hardware counter inferences.

| ID | key/value tile N | warps | stages |
| --- | ---: | ---: | ---: |
| old / aa | 64 | 4 | 4 |
| pipe | 64 | 4 | 3 |
| warp | 64 | 8 | 4 |
| narrow | 64 | 8 | 3 |
| wide | 128 | 4 | 3 |
| new | 128 | 8 | 3 |

Two overlapping factorials. Compare stages and warps at N=64. Compare
tile width and warps at three stages. Within each combination record
paired microsecond differences by block. Do not assume additivity or
attribute a unique share to these parameters. In particular, examine
new versus narrow and narrow versus old. At q=64 in full causal prefill
the masked loop in each CTA executes once. At q=65 the N=64 loop executes
twice, N=128 still once. The query launch grid is fixed. Expect a larger
jump in the old endpoint than in new, and a reduction of this difference
when only N is restored. Recheck at head counts from two language models,
noncausal operation, constant stride and adjacent lengths. Count algorithmic
loop iterations from source. A loop count does not measure GPU instructions.

## Inputs

238 rows. Batch one, FP16, causal prefill of 1 through 4096 tokens at
selected boundaries. Also noncausal inputs and suffixes after history
of 63 to 8192 tokens. Hold the long Q, K and V source buffers fixed per
geometry and independent process. Slice identical prefixes. Label the
three geometries source (8 query heads, 2 KV heads, D=128), q3 (16/8/128)
and qwen (14/2/64). Here all values are synthetic. Labels indicate head
geometry only. Keep K and V separate and contiguous by head. Full and
suffix inputs round capacity up to 64 and add another 64 rows, analogous
to [the upstream padded cache](https://github.com/InternLM/lmdeploy/blob/dccac60f1ec40c0a9cb2003962fd65abff3fc2b3/lmdeploy/pytorch/backends/cuda/attention.py#L148-L180).
Compare exact dense size as in M and a fixed stride of 8448 tokens on all
causal full source cases. Use a finite sentinel outside the logical input.
Validate the contiguous overlap at each adjacent pair using digests and
check padded and compact results against the same dense FP32 reference.

## Endpoints

Use M's validation limit and include every arm. Keep check failures,
exclude affected contrasts. Require duplicate old and post-capture
outputs to be exact and inputs and guards intact. Three independent
processes, randomized case and arm order. Graph event intervals, one
launch after a 256 MiB sweep and separately eight successive calls
following a warm touch (per-call). No changes of launch parameters
during timing. Measure 31 paired blocks. Main outcome uses the causal
padded single call. Use 95% paired block intervals for ratios and
microsecond changes. Call a regression if both later lower limits exceed
1.20, acceleration if both upper limits are below 1/1.10. Show 2 µs
and one-sided simultaneous bounds separately. Retain all comparisons
and avoid treating correlated rows as independent.

For each fixed adjacent pair subtract signed times between lengths for
every arm. Use extrema of two-sided exact median rank limits, allocating
0.05 over both held processes, all rows, timers and endpoints. Report a
positive or negative difference between jumps only when its propagated
interval excludes zero in both later processes. Avoid pairing unseen
blocks across independently scheduled lengths. The quantitative
comparison is conditional on the two process inputs and fixed software.
