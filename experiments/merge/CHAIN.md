# Q · Timer regime and repeated inputs

Short-call follow-up. The first graph pass of the LMDeploy panel gave
approximately 13.3 and 16.4 μs on the two sides of #4529 for one token.
That magnitude prompted an explicit check. We had already seen screening
data for K, L and M. Include **all** 23 changes, with the original
development anchor and 16 queries for each, including inputs with no
signal. This adds no changes or prospective detection opportunities.
Keep K, L and M as originally defined. Do not retroactively relabel them.

## Matched experiment

Keep the same binaries or historical modules, the exact draw for each
session, layouts, correctness oracles and NVIDIA environment. Validate
against the original input digests and launch records. Randomize case
order within each cohort. For every case and arm capture one CUDA graph.
Use the [CUDA Driver API](https://docs.nvidia.com/cuda/archive/12.8.1/cuda-driver-api/group__CUDA__GRAPH.html)
to add 1 or 16 copies of the same child graph to an empty parent.
Supply dependencies forming a directed chain, verify the edges and read
back every child's launches. The captured pointers, compiler-generated
code and within-arm arguments are shared. Only one parent is launched
per interval, which avoids a Python submission loop inside the timer.

For each input use 31 blocks per process with a random permutation of
four conditions, each with an independent permutation of old, duplicate
old and new. Restore state and touch 256 MiB before each arm. This is a
cache-pressure intervention. No cache occupancy measurement is available.

| Phase | Extra untimed body after the sweep | Bodies per timed launch |
| --- | ---: | ---: |
| cold1 | 0 | 1 |
| warm1 | 1 | 1 |
| cold16 | 0 | 16 |
| warm16 | 1 | 16 |

Save raw elapsed time before division. Check the last outputs of length
one and length sixteen both before and after timing, requiring both
lengths to pass. The in-place triangle operation is idempotent. Restore
its original input once per arm, flag the nine such rows and exclude
them in the same-input sensitivity summary. After the first application
they reread the triangularized input. The other mutable buffers are
outputs. Expert routing preserves its set-valued oracle for permutations
within an expert.

## What to infer

Compare each phase with the corresponding original single-call timing.
Report per-invocation medians, signed paired intervals, the fraction
below the 2 μs absolute floor, A/A alarms, observed count of distinct
elapsed times and paired order. Use the same paired bootstrap intervals
as the source panels. Screen in pass 0 and require both other passes'
lower bounds above 1.20 for a repeated harm or upper bounds below 1/1.10
for a gain. Apply the additional one-sided multiplicity and noise check
over all 391 cases, four regimes and two confirmation passes. Report
both the whole 16-query panel and its individual cells, with the
development gate separately recomputed in each regime. Keep a projection
with primary gate eligibility held fixed.

The warm1 to warm16 contrast probes the role of timing resolution,
inter-launch overhead and further reuse together. The cold1 to warm1
contrast changes only prior access. A 16-body chain cannot represent 16
separate cold requests. No difference here is attributed to measurement
error alone, nor to a particular cache or hardware event.
