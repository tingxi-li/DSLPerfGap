# R · Time, memory and the scope of the optimization

The [LMDeploy #4529 description](https://github.com/InternLM/lmdeploy/pull/4529)
targets a large expert count and lower memory use. It explicitly permits
unstable ordering within expert. A slower six-of-64 single-token query
in the M screen is informative for deployment, but by itself cannot
refute the author's objective. Do not present this proxy as the author's
reported performance test. This is a mechanistic follow-up on a screened
change. It adds no PRs, methods or claims about workload prevalence.

## Selection and boundary

Retain every routed prefill row and every recorded decode step of the
first request in each predefined group in [TRACE.md](TRACE.md). Use the
same 18 prompt identities per model from whitebadlabs,
[MoE routing traces](https://huggingface.co/datasets/whitebadlabs/moe-routing-traces/tree/7dd8d9cca234d89d4a39fe714855a04beff48477),
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Project onto
routing IDs only, cast to int64 and make layers contiguous. See the
[hashes and lengths](dispatch_trace_grid.csv). The records can reflect
prefix caching, quantization, early termination and generation limits.
No new batching. Treat request identity as the unit. The first six
identities are calibration, two groups of six independent of these and
one another are held out. Models share identities.

For each phase, a graph issues one historical assignment operation per
routed layer, in order. Inputs come from the actual trace. No other
operator, upstream weight or hidden state is replayed. Graphs reuse
fixed buffers and exclude input staging. There is no computation of
attention, router scores, expert projections, distributed communication,
scheduling or other service costs. Per-request sums measure cumulative
work of the isolated assignment component under a serial replay. They
are neither profiled fractions nor measured request latency. They cannot
establish a whole-model slowdown.

## Interventions

Use the historical M modules in the same environment. The revised path
packs expert and local index, sorts within the block, counts with atomic
updates and scatters after a prefix sum. For diagnosis cross two changes
on this exact code. Replace the packed-key sort with identity, or clamp
the phase block-size input to at most max(32, N) before its power-of-two
rounding. Here N is the number of assignments, not the number of tokens.
Retain atomic updates, prefix, output contract and compiler. Keep both
together as a fourth version. At large sizes the clamp may be inactive.
Log this as a control. Neither variant is a proposed production kernel.

For every recorded step and layer under every arm, before and after the
timing sweeps, validate that indices permute exactly all assignments, the
expert labels in that order are sorted, ranges stay in bounds and segment
sizes and the ends of all nonempty segments match the true histogram.
Zero-length segments may have any in-bounds equal start and end. Record
within-expert order differences separately. Require the whole phase to
pass or withhold its timings.

## Timing and allocation

Perform 31 randomized blocks on each complete routed prefill. Separately
perform five sweeps through each recorded decode sequence in order.
Copy each step outside the timer. In every step permute the six arms,
including the old duplicate. Touch 256 MiB before each arm. Use CUDA
events around the full sequence of routed layers at that step. Use
arm medians for prefill and medians of total sweep times for decode.
Also report how often the sign holds in all five sweeps. Add the two
estimates once to obtain a cumulative per-request proxy. Test 20%
slowdown and 1.10× speedup thresholds descriptively. Report paired
effects and sign intervals at request level for the twelve held-out
requests within each family. Do not pool steps as independent trials.

At the first and last routed layer, separately measure a warmed direct
call outside graph capture, with inputs already resident and outputs kept
alive. Use the increase in allocated and requested bytes at peak over
the immediately preceding baseline, and the live return allocation.
Log total requests to the allocator as a different quantity. Compare
shapes at the first token of decode and on the complete prefill. Reset
PyTorch peak counters only within this child process and retain a running
high-water mark. These are PyTorch allocator statistics and exclude
external memory use, the caching allocator's reserved pool and device
hardware counters.
