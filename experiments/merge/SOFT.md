# K3a. Isolating dispatch choices in two softmax changes

The first K process motivated this diagnostic. It is a targeted follow-up
outside K's query and confirmation counts. Keep
[122970](https://github.com/pytorch/pytorch/pull/122970) and
[144679](https://github.com/pytorch/pytorch/pull/144679) separate.
They touch a common path at different points in time. The two inner
revisions differ, including a change in remainder handling.

## Interventions

Each row uses the original K old and new libraries and a duplicate old
label. Build three additional libraries with [host-only edits](soft_build.py)
to the K bindings. All new flags are supplied through the previously unused
integer input. Use the same flags for nvcc, headers and private exports as
for the original K simulations. Extract every sm_80 cubin with cuobjdump and
use readelf to find all .text sections. Require byte equality by section
between each K library and its corresponding diagnostic copy, after removing
translation-unit identifiers from the kernel name. Retain SHA-256 and byte
length for each section. This checks the device code. It places no condition
on host instruction identity. Require zero-flag historical replays to produce
the exact same outputs and geometry as their parent.

### April change

For widths above 1024 the original dispatch uses an ILP-based power-of-two
block size. Its replacement sends 1024 threads and may additionally select
a shared-memory kernel. The new general kernel also changes internally.
Use the following interventions, allowing the corresponding reduction
scratch to scale with the block as in each implementation.

| Arm | Device implementation | Block | Shared-memory kernel |
| --- | --- | --- | --- |
| old, aa, o0 | parent | original | absent |
| wide | parent | 1024 | absent |
| new, n0 | landed | 1024 | eligible |
| small | landed | original | eligible |
| generic | landed | 1024 | disabled |
| small_generic | landed | original | disabled |

The original block formula need not be fast. Test sufficiency by applying
only the new block choice to the old operator. Test removal by restoring
the old block inside the new operator. Compare the two general kernels at
both block sizes, and isolate shared dispatch with each block size. A shared
route also requires eligible addresses, width and enough memory for the
current reduction scratch. For the case that needs special care near the
upper cutoff, record which kernel actually ran. The narrow persistent branch
does not change.

### January change

The later optimization extends persistent dispatch from 1024 to 2048 and
adds register specialization for up to nine elements per thread on the
same-dtype path. Leave the old library intact. On the new implementation,
compare its original call with n0, warp1024 (restore both earlier persistent
limits), no_reg (bypass the register route), and both (apply both changes).
The persistent route takes precedence. Disabling a register specialization
in a persistent case is a negative control. Check neighboring widths 9215,
9216 and 9217, including a shared-eligible and a general fallback.

## Grid and measurements

Use the same random numbers across historical pairs and across input offsets
for each shape and process. Sweep 25 widths in FP16, BF16 and FP32 at 1024
rows, with additional row counts and one-element address controls.
[The grid](soft_grid.csv) contains 130 settings per change. Geometry and
routes are predicted in [soft_design.py](soft_design.py) before capture.
The API provides names, launch dimensions and dynamic shared memory sizes.
We infer neither realized occupancy nor memory traffic from them.

For each arm require agreement with the K independently shifted FP64 softmax
within K tolerances and maximum per-row L1 error no larger than 0.00002,
0.002 or 0.01 for FP32, FP16 or BF16. Check all outputs after poisoning and
replay, input integrity, controls and exact within-arm repeatability. Exclude
a failing setting across all variants. Repeat in three fresh processes.
Randomize timer and arm order. Use a single CUDA graph replay per bracket in
31 blocks. The main timer sweeps 256 MiB before each start. The second replays
the same invocation immediately before each start. This contrast includes
the cost of any idle gaps between events and cannot determine cache-hit rates.

## Contrasts

Predefine the [pairs](soft_design.py). Each process supplies a paired median
with the project's bootstrap and the lower and upper one-sided simultaneous
rank bounds over all contrasts, both timers, settings, directions and both
confirmation processes. Retain absolute changes and duplicate-old drift.
The primary descriptive test of a regression is the K 1.20 held lower-limit
rule in the two later processes. A rescue requires both a confirmed original
regression and a restored variant whose two upper limits relative to the
old operator are at most 1.20. A change in the same direction within the
new implementation is also reported. Use the same time thresholds as K,
show inconclusive cases and test sensitivity to the preparation regime.
The results pertain to selected paths on this GPU.
