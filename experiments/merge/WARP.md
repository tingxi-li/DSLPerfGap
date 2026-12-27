# Two callers of the same warp primitive (H)

The performance change in [#11974](https://github.com/NVIDIA/cccl/pull/11974)
and the later repair [#13406](https://github.com/NVIDIA/cccl/pull/13406)
were known before designing this replication. This is an intentionally
selected longitudinal case with comparison changes. It supplies neither
an independent prevalence estimate nor a test-policy holdout. No A100
timings from H were available when the following contrasts were selected.

## Sampling and exposure

Fix [CCCL](https://github.com/NVIDIA/cccl/tree/88352debe9e15ef71628bf2006661a01b882f61f)
and take its entire first-parent history touching
'cub/cub/warp/specializations/warp_redux.cuh'. Retain titles matching
'optim|perf|improv|fast|accelera|speedup|regress' (case insensitive).
Keep all six changes including the repair. Compare merge to first parent,
rebuilding the complete public headers at each point with the same CUDA
12.8 flags and isolated shared objects for SM80. The history CSV has the
pull request head for identification only. Documentation and the chosen
operator per change follow.

|PR|operator|primary development proxy|
|---|---|---|
|[#11279](https://github.com/NVIDIA/cccl/pull/11279)|unsigned 64-bit XOR|full warp|
|[#11623](https://github.com/NVIDIA/cccl/pull/11623)|signed 64-bit sum|full warp|
|[#11827](https://github.com/NVIDIA/cccl/pull/11827)|signed 64-bit minimum|full warp|
|[#11974](https://github.com/NVIDIA/cccl/pull/11974)|FP32 minimum, also FP16, BF16, FP64|full warp, FP32|
|[#12665](https://github.com/NVIDIA/cccl/pull/12665)|FP32 minimum|segmented prefix length 17|
|[#13406](https://github.com/NVIDIA/cccl/pull/13406)|FP32 minimum, also FP16, BF16, FP64|8 rows per warp, FP32|

These are target-path proxies. The upstream
[benchmark](https://github.com/NVIDIA/cccl/blob/c2851cb221b134bc757246aa346f23e4ae62c8c0/cub/benchmarks/bench/reduce/warp_reduce_base.cuh)
uses a device-side [loop](https://github.com/NVIDIA/cccl/blob/c2851cb221b134bc757246aa346f23e4ae62c8c0/nvbench_helper/nvbench_helper/device_side_benchmark.cuh).
Its clock, dependency chain and handling of non-output lanes do not
define our metric. We time a complete CUDA Graph replay of one kernel
using events and read only the documented result lanes. No counters.

## Matched grid

For every (PR,operator,process) draw one 40320 by 32 contiguous matrix.
Use bounded integers, keeping signed sums in range. Include high bits in
the XOR. Floating-point data are finite exactly representable integers.
Validate every output and input against NumPy before timing and after
capture and replay. Preserve and mark failed checks. No claims about
NaNs, overflow, or all possible bit patterns.

For each matrix compute exactly 40320 outputs with 256 threads per CTA.
Compare the full WarpReduce.Reduce, its runtime prefix overload (lengths
1,8,16,17,31,32), TailSegmentedReduce with the same first segment and
a terminal segment for any remaining lanes (retain lane 0 only), and WarpReduceBatched.ReduceToStriped (1,2,3,4,5,6,7,8,9,16
rows per warp). All full-length rows have identical content and answer
across callers. Caller comparisons concern the *relative effect* at fixed
mapping. Absolute speed differences between mappings conflate grid size,
parallelism and API. Measure both one pass through global memory and a
register-resident loop of 128 iterations, with an opaque identity on input
and valid results, synchronization before storage reuse, and a single final
output. The latter is a synthetic throughput stress and all primary proxies
use it. A repeated result is never fed to lanes without a defined value.

* Time the original old/new code and an A/A old replay in every cell.
* For batched calls apply the same ownership check to *both* versions,
  restricting the final copy of the Redux path to lanes below B. This is
  the specialization of the later [#12121 fix](https://github.com/NVIDIA/cccl/pull/12121)
  for our only layout (one output slot, striped, B≤16, 32 lanes).
  The original may internally read uninitialized entries in non-owner
  lanes. Require agreement of the direction on the guarded comparison
  before using such an effect as evidence. In a fifth implementation disable
  the Redux shortcut on the guarded new side, keeping all calling code fixed.
* Disassemble each SM80 kernel offline. Count static REDUX and SHFL
  instructions and record the instruction word digest. They are path
  signatures. They cannot measure traffic, occupancy or dynamic issue rates.

Three independent processes per PR, randomized cell order and 31 randomized
paired blocks with three warm-ups, pre-event 256 MiB scratch write and queue
priming. Separate capture and verification from timing. A/A is stable for
a cell if its median ratio falls in [1/1.05,1.05] or its absolute median gap
is below two microseconds, in each process. Require all checks and A/A.
Report every cell. A proxy passes on process 0 when median new/old ≤ 1/1.10.
Use processes 1 and 2 for confirmation on the same cell, each with paired
bootstrap 95% lower bound above 1.20 and median added time ≥ 2 µs for harm,
or upper bound below 1/1.10 for benefit. Include a simultaneous lower bound
for harm over both confirmations and all H inputs for each paired contrast
under the conditional independent-block model.

## Pre-timing amendment

CPU disassembly of the initial 408-cell harness showed that a runtime valid
count can still use REDUX with an identity in the other lanes for FP32 min.
It did not exercise the segmented-shuffle specialization in #12665.
Accordingly, before any GPU execution, preserve the original count overload
at all lengths as a control and add the true segmented API under every
operator (552 cells total). Use that call with length 17 for #12665. The
initial files are in provenance/pre_segment. The GPU phase only uses this
expanded grid.

## Predictions fixed before executing

In #11974 the FP32 full-warp optimization should benefit the resident
workload. With B=4..8 the batched caller can pay repeated conversion costs
on SM80. The planned strongest contrast uses B=8. Require the guarded
path contrast, restoration under forced tree and an unchanged negative
control B=9 before attributing a regression to dispatch. Restoration is
a median no slower than 1.05 times guarded old in both confirmations.
Test the converse with #13406 at the same dimensions and check B=3, B=9
and FP64 for an unchanged path. Retain contrary results and nulls.
Repeated evidence from these two changes concerns a single mechanism.
