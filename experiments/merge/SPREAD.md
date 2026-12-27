# J3d. Vary the copy loop at constant decoder input and output

We designed this intervention after examining the first T5 process in
[J3b](ZOO_REPLAY.md), before either confirmation process or any measurement
of these variants. It uses the same real weights, tokens and matched ORT
session. The PR and repair enter the change count only as specified in
[J](ORT.md) and [J2](ROLLBACK.md). The following are our controls, with
no claim of a proposed patch or an independently sampled model.

## What changes

For a T5 sequence of length T at batch B the observed CUDA input to Tile
has T int64 values. It is copied B × T times into B × T² values. The
[merged implementation](https://github.com/microsoft/onnxruntime/pull/11053)
uses v adjacent elements per copy, one input vector per active CUDA
thread, a block of 256 and ceil(T / (256v)) blocks on the x axis. At
B4 T1024 the aligned input and output allow width 4. This can leave a
single block with a long sequential copy loop.

- Keep the actual merged binary as the reference and repeat it as A/A.
  Recompile the [same unit](spread_build.py) with the same flags. Disallow
  the width-four path alone, or disallow both width four and width two,
  by making only the host guards false. These interventions change the
  selected device function and can change the grid. They do not isolate
  the latency of a single machine instruction. On odd lengths both
  transformations select the original scalar path, a negative control.
- In a separate family leave the vector path intact. Partition each
  thread's loop over P groups along grid Y for each power of two from 1
  to 512. Group i performs the original contiguous range from floor(iR/P)
  up to but excluding floor((i+1)R/P), with R = B × T. Each group
  reloads the same input vector. Keep the vector width, x grid, block,
  total output values, output addresses and mathematical work fixed.
  This can change the read traffic, exposed parallelism, scheduling and
  instruction count. P1 measures scaffolding. This is a controlled
  decomposition change. There are no utilization or hardware-counter
  claims. P128 uses the block threshold chosen by the historical repair
  as a fixed number of partitions. It is not chosen by measured speed.
  The repair itself takes a different path in [J2](ROLLBACK.md).
- Replay all variants on captured data at B4 T511, 512, 513, 1022, 1023,
  1024 and 1025. Include B1 T1024 and T2048. These separate the width-two
  and scalar paths, both neighbors, two batches and equal output control
  B1 T2048 vs B4 T1024. T1022 adds a length to the prior panel.
- Predict that the scalar ablation will reduce the merge penalty especially
  at B4 T1024, with little effect on odd lengths. Predict that spreading
  repeats over 128 groups will reduce the long single-block penalty even
  at the original vector width. Do not require monotonicity, and report
  all P values. At full decoder scope test scalar and P128, including
  the A/A label. Expect the largest effect at the one-block T1024 case.
  Preserve small, adverse and unresolved effects.

## Measurement

Use the [same model contract](ZOO_REPLAY.md), one edited decoder and one
encoder, traces in separate untimed sessions, three processes, seven
requests per process, preallocated outputs and 21 complete randomized
blocks timed through synchronized return. Remap the three integer callback
slots in this process to the merged, scalar and P128 functions. Capture
and check all real calls, poisons, shapes, output equality and stock
agreement. Unmodified stock serves only as a reference outside timing.
Record device telemetry, input digests and the output check results. Compare
matching requests' token IDs and local inputs across J3b and J3d and
report whether the encoder hidden state hashes match.

For the local replay use 31 randomized blocks, 256 MiB cache preparation
before each single-call graph, identical input and guarded output addresses.
Check every graph node's symbol, grid and block, and compare the complete
output to the mathematical repeat before and after timing. The independent
unit for the model is the request. Local input is invariant over requests
and is timed once per geometry and process. Use [the same two later
processes](ZOO_REPLAY.md) and require the entire ratio interval beyond 1%
for a model effect. Report the single-call gain as robust when its lower
bound exceeds 1.10 after Bonferroni over 12 interventions × 9 sizes × 2
processes, the ordinary upper cost ratio is below 1/1.10, the saving is
greater than 2 µs at both upper limits and A/A passes. All times refer to
the merged baseline here. The comparison to the parent and to the actual
repair remains separate.
