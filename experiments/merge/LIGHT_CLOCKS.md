# What makes a merged LightLLM change slower in an ordinary call?

## Scope decided after the first timing

In [LightLLM](LIGHT.md) all additional inputs for the five directly
matched changes sped up on both kinds of graph replay. The original
host comparison changed the invocation, timer and preceding work
together. Among the five changes, #1675 and #1676 had confirmed
slowdowns on synchronized host calls. One of #1675's three published
examples was already slower there. Only #1676 cleared the host gate.

Select both changes, **all** 75 and 66 inputs including the six public
ones. The earlier 29 and 24 extra inputs with host losses are a
descriptive subgroup, not the sampling frame. This test of an explanation
is conditional on earlier observations. Do not change the published
panel, the original labels or the PR count. These PRs have the same
contributor. A result here is specific to the implementations and
execution environment. Do not infer a framework-wide incidence or
claim to reproduce a deployed server.

## Interventions on one call

Use the original [input file](light_grid.csv), independent random seeds,
the same source hashes, original bindings, data types and default tuning.
Repeat each of the following inside every workload and process.

| Arm | What the measurement includes |
|---|---|
| old, aa | Unmodified PyTorch parent and duplicate parent with fresh results |
| new | Unmodified merged wrapper, including the default allocations |
| pool | Pass a cyclic pool of the four or five original buffers through the merged wrapper's existing alloc_func argument |
| bound | On the same stream with the exact same pool, invoke the two already resolved Triton backend launches in order, using their captured arguments |
| g_old, g_aa, g_new | Replay one complete captured invocation of the corresponding original call |

The pool is a diagnostic for this shape, device, stream and sequence.
It reuses the buffers including outputs and incurs the Python cost of
supplying them. Do not read a prior result after the next call. Record
each allocation's shape, stride and type, and check alignment. For the
bound variant observe the two backend calls of the **pooled** path
outside all measurements and retain strong references to the original
tensor and scalar arguments. Do not change a kernel body, launch grid,
compiled function or input address. No recording hook runs during a
timed call. Check on the same inputs that the default wrapper selected
the same launchers and non-pointer arguments. On separate captures
compare kernel symbol, launch geometry, shared memory and node type
for all three merged variants and the two parents.

The pooled contrast estimates the net effect of supplying reusable
buffers. The bound contrast also removes shape checks, Python wrapper
logic, launch preparation and JIT cache lookup. It tests the **combined**
cost of that work. It requires a fixed input address and is not a
drop-in replacement for the original API. Both contrasts use the same
original parent. A diagnostic gain does not by itself establish fair
performance against a parent that also reuses buffers.

## Work preceding a call and timing

Use one stream and a synchronized start. Randomize the order of four
conditions in each of 31 blocks. Independently randomize all eight arms
inside each condition. Retain results until synchronization. No other
process may use this GPU.

1. **Wall**. No CUDA events. Record elapsed host time including device
   synchronization and also record the host duration up to return.
2. **Write**. Repeat with a 256 MiB device write and a synchronization
   immediately before timing, outside the interval. This controls the
   preceding work without relying on cache counters.
3. **Event**. Bracket one call from an empty queue with CUDA events.
4. **Lead**. Repeat with 3,645,000 clock cycles of preceding device work
   (nominally 3 ms at 1215 MHz) before the start event in the stream.
   Query that event immediately after submitting the end event. Use the
   lead contrast only if it was pending for every arm in every timed
   block of both confirmations. Never drop individual slow blocks.

The event interval can include gaps. The time to return to the host
can include waits. Neither is a sum of kernel durations. The six
readouts are wall, return, write, write-return, event and lead.
An acceleration on graphs and a slowdown on direct calls under the
**same wall clock** would rule out timer choice alone. A change in sign
when the work was submitted in advance would show sensitivity to
submission timing. Interpret it alongside the within-call controls,
rather than as a unique explanation.

## Checks and decisions

Before measurement use a separate untimed process for each PR. Check
all variants on every workload, overwrite input values at the original
addresses and verify every variant again. Poison reused destinations
before checks. Preserve input values. Require first-index selection
including exact ties, exact FP32 maxima and the same FP64 log-probability
reference and tolerances as [the original study](LIGHT.md).
Measure in three new processes per PR, rechecking inputs and outputs
before and after the blocks. Retain every failure. Exclude a setting from
all timing contrasts on a numerical failure. Do not time a PR if its
preflight is unresolved. Record any amendment before continuing.

Estimate the median paired ratio within each process. Use the average
of the two confirmation medians as a point summary. The first process
is descriptive. Bound each confirmation with order ranks 11 and 21 of
31 observations and envelope the two intervals and both applicable
parent controls. Use the direct duplicate for direct calls and the graph
duplicate for graph replays. Require their median ratio in [1/1.05,1.05]
or an absolute median difference under 2 µs per confirmation.
Report unstable and unresolved results separately.

- For new, pool, bound and graph versus their own parents use the
  original local rule. Loss requires a lower bound above 1.20. Gain
  requires an upper bound below 1/1.10. Also record whether the lower
  bound on the increment exceeds 2 µs. A bounded effect requires the
  entire interval inside (1/1.10,1.10).
- For pool versus new and bound versus pool, require an upper bound on
  the ratio below 0.95 and on the increment below −2 µs for a material
  reduction. Use symmetric lower bounds above 1.05 and +2 µs for an
  increase. Require a stable direct duplicate. Report ratios, gaps and
  uncertain cases. These are additional interventions, not PR counts.
- Sensitivity uses ranks 3 and 29 simultaneously over 141 inputs,
  six readouts, six contrasts, up to two parents, two confirmations,
  two tails and two metrics. As elsewhere, this calculation assumes
  independent blocks within a process. It does not assume independent
  settings, or extend the inference beyond the tested workloads.

For each PR report all new graph-gain / direct-loss pairs on wall
time and how many have the opposite sign. Report both the full menu
and the previously flagged extras. In the former subgroup count
confirmed gains and remaining losses versus the parent under each
intervention, retaining unresolved, unstable and missing separately.
Also count paired reductions, including when they do not reverse the
original effect. Preserve all settings, including any disagreement
with the earlier screen.

## Repeat

Use the pinned environment and the original historical LightLLM
checkout. Run only the two measurement commands under the device lock.

~~~bash
python -m experiments.merge.light_clock_suite --smoke
python -m experiments.merge.light_clock_suite
python -m experiments.merge.verify --stage light_clock
python3 -I -S experiments/merge/check_light_clock.py
~~~
