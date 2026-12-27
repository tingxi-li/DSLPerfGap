# Two predictions about assigning work on the A100

## Status and stopping rule

Written on 27 December after the original [A100 checkpoint](../../analysis/merge_checkpoint_zh.md)
and before running any of the three FBGEMM changes on the GPU. This is an
internal, versioned protocol. We have read upstream performance reports,
comments and source. The authors already describe short lists and parallel
splits. Our test concerns the direction of two matched timing interactions
and their limits across implementations. We do not claim discovery of
either optimization or a blind probability sample.

The paper asks when the effect of a landed forward change reverses and how
that affects inference. RQ1 characterizes changes within recorded workloads.
RQ2 first changes a single input coordinate, then tests explanations with
both versions, fixed inputs and controlled code. RQ3 follows the actual
consumer, request and replacement scope. Thresholds and test order are
secondary sensitivity analyses. Neither existing model panels nor PR counts
are expanded by this protocol.

Use [PyTorch #43354](LANES.md) and [ORT #11053](ROLLBACK.md) as development
cases. Both already had known failures and controls. The new cases are
[FBGEMM #6835](BAGS.md) and [#6998](SEGMENTS.md). These are different CUDA
implementations in **one** new repository. #6835 is opt-in. Its extension
#7021 is a dependent test of dispatch, never a third independent family.
Historical means a pinned pair of forward paths in a common ABI. Do not
count our variants as PRs. Include the original frozen BAGS and SEGMENTS
panels as external checks. No other queued group is authorized by this
protocol. Finish after both predictions have a recorded outcome, including
refutations, an independent analysis, an integrity check and a reproducible
archive. Do not look for additional winning inputs after seeing times.

## Common design

Use the same A100 stack and clock procedure, no performance counters.
The panels compare old, another old capture, the landing, and controls
within each setting. Interleave all settings of a given PR in each of
31 randomized blocks. Refill or check buffers outside the timed operation.
Time one CUDA graph replay after a 256 MiB write. Use an immediate replay
as a second preparation. Use a separate preflight and three fresh timed
processes with different inputs and order. Require exact outputs, unchanged
inputs and guards where applicable. Check the bounds operator for three
known consumed out-of-range indices in a separate preflight probe. Exclude
invalid data. Keep unsuccessful attempts. Inspect the graph grid, block,
function and shared memory off the clock.

Use one runtime-parameterized binary per operator for the principal
control contrasts. Keep launch count, per-block thread count, allocations
and the operation contract fixed across these controls. Zero the segmented
sum output before each split reduction inside the graph. Require a
separate **untimed** instrumented build of the same source to count loop
elements by thread and record the SM ID of each block. For the uniform
inputs compare those counts to the exact lane and block assignment. For
the block panels also count blocks with at least one useful operation.
SM IDs visited across a kernel are distinct from simultaneous residency.
These probes do not measure executed instructions, occupancy, transactions
or bandwidth. Do not attribute the entire effect to any one of them.
Report reads, writes, index overhead, atomics and differing work as limits.

## L. Short lists and threads per list

Compare writing repeat indices with checking indices using the same list
lengths. The two PRs run in **opposite directions**. Repeat changes from
one thread to a warp, #6835 can change from a warp to one thread. Use
uniform lengths L in {1,4,8,16,32,64}, m in {131072,262144,524288,1048576,
4194304} lists and mL at most 16777216. The unit of useful work W is one
index written or checked. These are different operations. No cross-PR
latency ratio is meaningful.

* Primary A is m=131072, L=32. B keeps m fixed and sets L=1. Also
  test a fixed-W pair with the same A and B=(4194304,1). Retain every
  scale, other fixed-m pair and fixed-L control. The two endpoints
  must be valid in each version. Expect the historical new/old ratio
  to rise by a factor over 1.20 on Repeat and fall below 1/1.20 on
  #6835 from A to B. Predict a confirmed gain and loss on Repeat, and
  the inverse on #6835. Report failure to reach either margin.
* In a common implementation of each operator fix 512 blocks of 256
  threads. Use 1, 4 and 32 threads per list with the same machine code
  and constant thread count. Change only the two dimensions of the
  block. Give the Repeat inner loop a runtime width. Use the landing's
  generic checker for #6835. For the uniform shapes all threads assigned
  the same lane index see the same number of list iterations. Predict
  the fraction of threads executing the element body for width 32
  will fall from one to 1/32, and remain one at width 1. All 512 blocks
  should have work. At B predict T32/T1 > 1.20 and T4/T32 < 1/1.10.
  Predict the B-to-A interaction for T32/T1 exceeds 1.20. For a narrowing
  from 32 to 4 predict Q = (T4/T32 at B)/(T4/T32 at A) < 1/1.10.
  Verify a real saving at B separately from any sacrifice at A. Changing
  width also changes addresses across lanes and per-thread loop lengths.
  These are claims about the mapping, not an isolated lane-efficiency cost.

## G. Few independent blocks

On Tile #11053 one unsplit block reads 256 four-float vectors and
reuses them L times. On integer segment sum #6998 one unsplit block
reduces 256L integers from a uniform segment. Let m be the unsplit
block count. Use m in {4,16,64,256}, L in {32,128,512,2048} with
mL at most 32768. Match output work 1024mL floats on Tile and input
work 256mL integers on the sum. For equal W reuse values. Separately
show payloads, initialization and input sizes.

* Primary A=(256,32), B=(4,2048) keep W fixed. Also examine A=(256,128),
  B=(4,128) holding loop length fixed, and fixed-m controls. Expect the
  native ratio to increase by a factor above 1.20 on Tile and decrease
  below 1/1.20 on #6998. Predict a Tile reversal. The new sum changes
  reduction order and work as well as splitting, so a reversal is **not**
  required or predicted for that PR. A response of one component cannot
  by itself explain the entire change.
* Split the L iterations across Y=2,8,32 blocks at fixed input, with
  the same binary on either end. In the sum keep the same initialization
  and atomic code throughout. Split the Tile repetition loop by the
  same strided rule. Include a sham with 32 blocks launched per task
  but only two performing payload work. For m=4 expect 8 working blocks
  for Y=2 and the sham, 128 for Y=32. Require at least twice as many
  distinct SM IDs with payload work at 32 as at 2. For A require at
  least 90% of the device's SMs visited by working blocks at both widths.
* Let R=T32/T2 where the subscripts are effective splits. Predict
  R(B)<1/1.10, T32(B)/Tsham(B)<1/1.10 and Q=R(B)/R(A)<1/1.10.
  Record if adding idle blocks alone improves the B endpoint. Report
  performance at A in absolute units. Each additional Tile block reads
  another copy of the input, and each sum block has its own reduction
  and atomic update. Treat those as competing effects.

## Decisions

For each contrast form the ratios, differences, interactions I and Q
**within the same block**, then take a median. Use run zero only for
screening. Use the mean of the two confirmation medians as a display
estimate. For decisions require both independent confirmation processes
and, for historical contrasts, both parent baselines. Take envelopes of
order statistics 11 and 21 of 31 in each process. For simultaneous
sensitivity use ranks 3 and 29 across at most 200000 one-sided tails
including both metrics, directions, preparations, references and processes.
The signs are assumed independent within a process. Repeat with paired
absolute savings over 2 microseconds. Require parent A/A median within
[1/1.05,1.05] or absolute paired median drift below 2 microseconds at both
endpoints. Report secondary preparation and primary separately.

Historical gains require upper < 1/1.10, losses lower > 1.20. Keep the
status of the original PR separate from that of the proposed intervention.
In each prediction a bound beyond the required margin supports it. A
bound wholly on the other side refutes the specified magnitude, including
smaller effects in the expected direction. Report the sign too. Overlap
is unresolved. An invalid control, missing target movement, or unstable
baseline is uninformative. For the primary L verdict require measured
mapping and all four timing predictions on T32/T1, T4/T32, I and Q.
For G require measured block and SM coverage and the three timing
predictions. Mark a successful target change with any refuted component
as a failed joint prediction. Separate gross savings, losses elsewhere
and changes smaller than a practical margin. A response on a control
without a historical reversal does not establish recurring reversals.
Summarize per implementation first and show both families even if one
fails. This small deliberate selection cannot estimate generality.
