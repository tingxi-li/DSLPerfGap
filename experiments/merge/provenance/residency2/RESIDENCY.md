# Equal launch size, different per-SM limits

An explanatory follow-up to the [two PyTorch TopK edits](BOUNDS.md)
on A100. This panel is post hoc with respect to those measurements.
On the first edge, 66 of 68 single-call total losses were also confirmed
in the launch-only arm. For 432 rows of 32,768 FP32 values, sorted k=32,
the declaration contrast alone cost about 25 percent at a fixed block
size of 512. It did not clear the original simultaneous bound. We know
that result, and the 32 versus 40 registers reported by ptxas. This
follow-up includes both independent new inputs and a controlled resource
intervention. It is not another PR sample.

## Question

At this size is the time difference sensitive to how many blocks the
device can host simultaneously? The A100 used here has 108 SMs. For
512-thread blocks, 32 registers per thread would permit four resident
blocks per SM from a register budget of 65,536, while 40 would permit
only three. This arithmetic ignores allocation granularity, shared
memory and other constraints. Independently query the driver on the
actual loaded function, with the actual block dimension and shared
allocation. Do not assume that the maximum is achieved. No counters,
profiler, clock changes, recompilation or substitutions of kernel code
are involved in the intervention.

[CUDA driver occupancy API](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__OCCUPANCY.html)
reports a static upper bound in blocks per SM. The ratio
ceil(rows/(3×108)) / ceil(rows/(4×108)) only predicts exposure to
an extra round of scheduling in an idealized model. Work may overlap
and durations vary. We use equality or inequality of these ceilings as
a pre-specified grouping. We do not assume a throughput ratio or infer
dynamic occupancy, stalls or memory traffic.

## One-byte intervention and negative controls

Keep the original and merged binaries of #60314 unchanged. On the old
binary at 512 threads find D, the largest dynamic shared allocation in
bytes with an API bound of four. The next byte must give three, while
D−1 and D give four. Require the merged binary to give three for D and
D+1. Verify the number of SMs, register counts, static allocations and
the bound at all relevant settings before timing. Require both D and
D+1 to fit without opting into a larger per-block limit. Reject this
design explicitly on an incompatible device.

[Change the captured kernel node](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__GRAPH.html)
before graph instantiation. Copy all arguments to owned storage before
the update. Check the entire argument byte sequence before and after,
the function identity, instruction digest, dimensions, optional sorting
nodes and recorded reservation. Only the selection launch receives the
reservation. The kernel does not access these extra bytes. Preserve
the default cache preferences. A changed reservation can also affect
the memory partition and scheduling. It does not isolate register use
as a unique cause, even if both negative controls hold.

Randomize these arms together. Allocate separate output buffers.

* At zero reservation repeat the original (1024), duplicate, capped
  parent (512), duplicate capped parent and the merge (512).
* Use the old binary at 512 threads with D−1, D, D+1 bytes and duplicates
  of D and D+1.
* Use the merged binary with D and D+1 bytes and a duplicate of D.

The contrasts are total merge over original, launch-only over original,
merge over capped parent, the adjacent decrease on the old binary,
the adjacent increase on the old binary, the same increase on the new
binary, new versus old at D and new versus old at D+1. Each contrast has
a matched duplicate denominator. Report each contrast separately.

**Primary test.** For the original 432-row setup, repeat the declaration
comparison. Ask whether it persists at D and whether old(D+1) versus
old(D) independently produces a loss. Check old(D−1) versus old(D)
and new(D+1) versus new(D) against a two-sided 5 percent tolerance.
Check new(D+1) versus old(D+1) against that same tolerance. Report all
outcomes, including unexpected directions, inconclusive controls,
and sensitivity to multiplicity. Test the same prediction independently
on the other input shapes. There is no extrapolation to another GPU.

## Workloads and analysis

Use the recorded [grid](residency_grid.csv) of 288 inputs.
Cross FP16 and FP32, 4,096 and 32,768 columns, sorted and unsorted k=32.
Use rows 108j−1, 108j, 108j+1, 108j+54 for j from 1 through 8, plus
5, 60, 1,024 and 1,080 rows. Within each of four width and precision
groups and one process, use prefixes of the exact same normal input.
The one-row increments preserve every pre-existing row. Use three
independent processes per group and an untimed preflight on a fourth
seed. Check exact reference scores, indices in range, unique and
correct, untouched sentinels and input integrity, as in BOUNDS.md.
Sorted results must exactly match a full descending sort.

Collect 31 paired blocks with randomized arms for a single graph after
a 256 MiB write and for a single replay immediately after an identical
replay. Use process zero as screen. Require both other processes and
both denominators to clear 1.20 at the lower endpoint of the paired
95 percent bootstrap intervals to confirm a loss. For a gain require
upper endpoints below 1/1.10. The 5 percent tolerance requires every
interval wholly inside (0.95, 1.05). Unresolved cases remain open.
Require all corresponding duplicate medians within a factor 1.05
or below 2 microseconds of drift. Repeat with simultaneous order bounds
for 288 cases × 2 schedules × 2 processes × 8 contrasts × 2 denominators
× 3 endpoints. Also report the lower bound on absolute increments.
Use the mean of two confirmation medians for reported ratios.
