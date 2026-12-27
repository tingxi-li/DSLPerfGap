# M2b. Match launch configurations on the unchanged decode control

Review of [the incomplete run and the diagnostic](BACKEND_RECORD.md)
identified a difference outside the modified kernel. Both historical
#3465 packages carry **identical** pagedattention.py. This file has a
Triton autotuner with 16, 8 and 4 warps and two stages. Each imported
module selects independently. Only the #3465 one-token bypass runs this
specific operator. Neither #3465 prefill nor the separate #3510 historical
files use this autotuner for the target computation.

In the incomplete original Qwen2.5 recording the block sizes were 128
and 256 threads in the parent and merged bypass. The isolated diagnostic
chose 128 in both. The original [preflight](attempts/backend/smoke)
also chose 128 in both. The [second preflight](attempts/backend/smoke2)
chose 256 and 128. At total length 64, request 1, its full-model new
and restore arms failed strict equality with the old output. Both were
within the numerical tolerance. These are valid negative-control failures,
kept separate from the timed cells. Notice that #3465 modifies prefill
only. A split of the unchanged decoder's launch cannot identify an effect
of the PR. These observations alone cannot establish causality.

Before any more M2b timing, bind this single tuning list in both packages
to its existing 4-warp configuration. Use [the paired wrapper](backend_fixed.py)
and repeat the numerical preflight on the original requests. Check actual
thread counts in every recorded graph. Qwen3 run zero already used 128
threads across both versions and all cases. Retain it. All other kernels,
active interventions, data, orders, clocks and tests are unchanged.
Keep the inherited original failure in the reporting rules. Also report
the contrasting preflight result explicitly. Separate the test of changing
the unchanged decoder's warp count from inference about the optimization
itself. No comparison of compiler versions.
