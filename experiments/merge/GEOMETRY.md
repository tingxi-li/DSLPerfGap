# Same input, same device code, different launch geometry

This is a conditional mechanism test. We saw narrow-slice losses in
[Paddle #72225](https://github.com/PaddlePaddle/Paddle/pull/72225) and
[Paddle #72623](https://github.com/PaddlePaddle/Paddle/pull/72623).
These related changes share a planner and count as two changes within one
project. No additional independent PR is claimed.

## Inputs and timings

Repeat the full 48 earlier examples with new draws. Separately match a
matrix of 8192 rows to a view with leading dimensions 8 by 1024. Use
flat indices for Gather and row-column pairs for GatherND, with an exact
bijection and identical output. Use both the leading-axis and explicit
singleton-leading-dimension Gather routes. Verify full values, flat
indices and target bytes by hash on every matched triple, then compare
outputs on device.

There are 226 new tuples, 678 measurements per process across the three
routes. Use FP16 and FP32, 18 widths, five index counts, and independent
uniform indices. Add repeated, hot-16 and cycling indices at five selected
widths with count 4096. Include widths from 1 through 1024 in powers of
two at a fixed 32,768 output elements. Shared shapes use common input
seeds. The two precisions use the same representable values. A single
width can appear in several controls. Count it once per defined tuple.
Earlier and common panels can exercise the same shape. Keep them apart.

Use three independent processes per PR plus one untimed commissioning
pass. Check output equality, input immutability, guard regions, names,
grid, block, vector width and dynamic shared bytes. Keep the real old
and new versions. The old duplicate uses separate output storage. Reuse
the new output address in every modified host call. Preserve temporal
ordering on a single stream. Capture and poison each result outside
timing. Verify each independently before the timers and after each
schedule. Abort on an invalid control instead of inferring a speedup.

In the primary schedule, time one graph after a 256 MiB scratch write.
Use 31 paired blocks with randomized arm order. Separately time graphs of
eight consecutive operations after a preceding eight-call graph. The
latter covers both old arms, new, twin, grid and plan. Check each repeated
node set against its single-call graph. Normalize by eight.

## Launch interventions

The landed planner uses the largest supported vector width dividing
the contiguous slice, up to four, and targets four vectors per thread.
The device loops stride by the total threads times the vector width.
Override decisions on the host after legal vector widths are computed.
Use the same recorded compiler and compare the full original source hash
before transformation. No device kernel body edits are allowed.

| Arm | Vector width | Threads per block and number of blocks |
| --- | --- | --- |
| old, aa | Parent | Parent |
| new | Landed | Landed |
| twin | Landed | Unmodified decisions in the controlled binary |
| grid | Landed | Same block, grid large enough for one vector per thread |
| plan | Landed | Run the planner for one vector per thread |
| scalar | 1 | Landed geometry, selected before overriding vector width |
| previous | Landed | The exact parent block and grid for the same input |
| both | 1 | Parent block and grid |
| unit | 1 | Replan for scalar reads at one element per thread |

The key pair is grid versus twin. It must use the same kernel, arguments,
block, shared bytes and stream. The grid may remain unchanged when
ceilings coincide. The plan arm can also change threads per block. The
direct comparison of the two originals is new versus old. For the
non-core controls do not infer how full framework integration would
affect the result.

## Analysis

Use run zero only for screening. In each later process require the
bootstrap interval to clear the relative threshold in the same direction.
For primary slowdowns require a lower bound above 1.20 for each old
denominator and median drift of the duplicate within a factor 1.05 or
below 2 microseconds. For intervention contrasts against twin require an
upper bound below 1 / 1.10 for an improvement. Count a rescue only if
new and twin both have confirmed losses and the intervention also has an
upper bound below 1.20 against both old denominators. Show absolute
increments, changes in existing gains and newly introduced losses.
Publish stricter order bounds across 726 inputs, two schedules, two
confirmations, three denominators, eight non-baseline arms and three
one-sided tests. No efficiency claim follows from a non-significant
loss. Do not require the result to hold across both schedules.

Report a conditional routing diagnostic. When the landed grid has fewer
than twice the device's SM count, use the grid arm, else twin. This
cutoff draws on a threshold in the existing planner. We inspected
earlier outcomes when designing this diagnostic. It is not a prospectively
validated recommendation. No hardware counters or occupancy measurements
are implied by counts of launches.

Rebuild the variant with experiments.merge.fw_variant --kind geometry.
Check the grid via experiments.merge.geometry_design. In a clean study
tree run experiments.merge.geometry --pr P --run R for both PRs and run
numbers zero through two. Use --smoke --out DIR separately.
