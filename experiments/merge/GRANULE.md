# J4. Which short regressions survive grouped timing?

This follow-up concerns the two short confirmed regressions from J.
In that study the absolute lower bound of #4012 was just above two
microseconds. We also saw clustered CUDA event times on other short
operations. Motivated by those observations, test sensitivity to grouped
timing and buffer reuse, then intervene on the actual source. No new PRs
and no change to the J admission decision.

## Source and controls

Keep J's historical binaries, compiler, upstream checkout and host
bindings. All controls have the **same output contract** as the submitted
change, including initialization, even for a single observed call.
Record digests of the merged and altered translation units and the first
parent, current and control shared libraries.

- [OneHot #4012](https://github.com/microsoft/onnxruntime/pull/4012).
  When unselected outputs should be zero, the merge clears the output then
  writes the selected elements. The earlier dense path writes every
  output element, selected or not. The dense control disables only the
  new branch. The zero_dense control keeps the new initialization and
  then invokes the dense kernel instead of the sparse kernel. Thus
  zero_dense versus dense isolates the redundant clear, and new versus
  zero_dense changes the write algorithm with the clear held fixed. All
  three should agree for a nonzero off-value, where all bypass this branch.
  Predict a penalty for adding the clear at very small sizes, with room
  for the sparse kernel to recover at large depth.
- [GatherElements #4989](https://github.com/microsoft/onnxruntime/pull/4989).
  The change introduces processing up to 16 elements per thread and changes
  index type handling and address calculation. Compile two copies of the
  merge changing the single thread_worksize constant to 1 or 4.
  Match the predicted grid against the recorded launch. The constant
  controls work per thread, unrolling and grid size together, so this
  cannot isolate one of them alone. Predict a loss on small arrays and
  a reduction in that loss with one element per thread. Check whether that
  alternative loses large-input gains. Never infer occupancy from elapsed time.

## Menus

Repeat all 34 core cases for the two changes, including both original
development cases, under new seeds. Report these separately from the
targeted inputs below. The two original cases of interest are marked in
the [ledger](granule_grid.csv). The union of all menus is diagnostic.
Cases shared between different menus retain separate draws and do not
serve as independent PRs.

- For OneHot vary the number of indices (4, 64, 256, 1024, 4096), depth
  (2, 32, 1024), location of the added axis and off-value (zero or
  minus one). Share the index data within a count and depth.
- For GatherElements with input equal to output shape (32, width),
  cross 19 widths with both axes, both integer widths and two index
  conditions. The random indices are restricted to the common valid
  range so that both axes can use identical values. The ordered cases
  return the exact same payload on both axes. Both index representations
  use the same integers. Include the original width 48 and its two
  neighbors. Also scan 30 one-column examples returning the input in
  order, varying by one element around 10 thresholds. The control outcomes
  for a single coordinate can be compared separately from the original
  multi-factor grid. All sources, including negative cases, are available.

## Timers

For each arm, construct a graph with one call, a graph with 16
successive calls at the same addresses and a graph with 16 distinct
input and output addresses. Match data values across all copies. Standardize
256-byte alignment, insert guard regions around each slot and verify that
unused outputs stay poisoned. Each case has a second invocation of the
same old implementation with separate outputs as a negative control.
Test exact equality to an independent PyTorch reference, input immutability,
all guards and the per-graph launch counts and roles. Also check execution
without graph capture before timing.

| Mode | Calls between events | Address sets | Scratch before the start event |
|---|---|---|---|
| cold | 1 | 1 | 256 MiB |
| repeat | 16 | 1 | 256 MiB |
| rotate | 16 | 16 | 256 MiB |
| steady | 16 | 1 | none |

These are three separate factors. Grouping amortizes graph entry and
event quantization and also puts calls closer together. Rotation changes
the address footprint. Neither the scratch nor rotation guarantees any
particular cache state. Never interpret a grouped throughput number as
a single cold invocation. All measured intervals include one graph
replay. Raw samples are in microseconds **per graph**. Divide by the number
of calls, with the paired block, never an individual call in the graph,
as the sampling unit.

Generate three fresh processes in randomized input order, paired in
31 shuffled blocks per mode after warmup, randomizing mode order as well.
Apply the J ratio rules separately in each mode to the two later
processes. For each contrast the stricter signal additionally requires
a stable old/old comparison (within a 1.05 ratio in either direction,
or under 2 µs difference), both ordinary lower bounds on the paired
difference above 2 µs and simultaneous one-sided lower limits above 1.20
using 276 × 4 × 2 comparisons. Per-contrast adjustment does not give a
family-wide guarantee across all mechanisms. Record a rescue if the
submitted loss confirms, the control is faster than the merge in both
processes and both upper limits of the control versus old are at most
1.20. Also report when a control would introduce a loss elsewhere.
