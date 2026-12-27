# J3b. Carry the actual Tile change and its repair through ONNX inference

This mechanism study follows the [placement census](ZOO.md) and
[controlled study](ROLLBACK.md). Only one optimization history, three
historical endpoints. It adds deployment settings, no independent PRs.
Untimed exploration includes structural inspection with synthetic inputs
and test forwards. The matched host runtime, compiler and clocks stay fixed.
No claims about timing a historical release of the whole runtime.

## Panel and evidence for deployment

- Use the real unquantized weights with active GPU Tile. Keep the latest
  unquantized graph per such family, retaining the only BERT export with
  this op. [Selection and inputs](ZOO.md) precede latency measurement.
  [Schedules](zoo_design.py) use the 21 distinct input slots across three
  processes for each model, seven per process, pairing all settings of
  the same model and request. The unique input images or documents
  numbered in [the ledger](zoo_requests.csv) are assigned before timing.
- BERT-SQuAD-8, length 256, batches 1, 4 and 32. SSD-MobileNet-v1-12,
  side 300, batches 1, 2 and 4. Tiny YOLOv3-11 and YOLOv3-12, batch 1,
  sides 320, 416 and 608. Time first, first half, last and all sites where
  two or more survive. Define order by the observed stock execution at
  nominal size. Test an identity Tile as a negative control where applicable.
- T5 decoder, batches 1 and 4, matched encoder and decoder lengths 32,
  128, 256, 511, 512, 513, 1023, 1024, 1025 and 2048. The unmodified
  T5 encoder computes resident hidden states once per request outside the
  decoder interval. Report this as complete decoder scoring with real
  states, not a generation service or the sum of encoder and decoder.
  Compare size neighbors and pairs of equal Tile output count at batch 1
  length 2T and batch 4 length T. The amount of work elsewhere in the
  decoder can differ. Never use these as matched full-model FLOP controls.
- Predictions conditioned on J and J2. In the T5 range construction
  the optimized launch can have few blocks and many repeats. Expect
  material operator penalties especially at vectorizable lengths. A
  small absolute delay or a single occurrence may dilute this in a model.
  Expect short YOLO grid operations to have small model effects even with
  several calls. The historical repair should reduce confirmed penalties
  when its input grid is small. No hardware utilization estimate.

## Mechanism and measurements

Original inputs and the fixed runtime are in [ZOO.md](ZOO.md). Use a
non-timed execution trace of the original with the first request in the
fold, and the same trace of the changed graph. Raw records contain
provider and op counts, target shapes and the digest of sorted other
node names, types and providers. Drop all profiler durations. Require a
matched number of CUDA calls by actual name. Check other operator counts,
noting differences in the analysis. Measure fresh sessions without
the profiler. A counter inside the callback records the number of
actual calls per implementation per site. All probes run sequentially.

The [graph edit](zoo_overlay.py) only replaces the observed CUDA Tile
nodes with a [custom domain](https://onnxruntime.ai/docs/reference/operators/add-custom-op.html).
The [C++ adapter](zoo_bridge.cpp) requests CPU repeats and CUDA data and
output. It uses the caller's stream and retrieves shape and repeat
arguments for each invocation. Host checks and per-call binding are
inside the full timer. Reuse the [historical code](rollback_build.py).
The endpoints implement INT32 through FP32 and INT64 through FP64
according to their actual byte-width dispatch. For INT64 we change only
the two pointer types in the host shim. The device functions are identical
to the corresponding revision and perform no arithmetic on copied values.
A non-expanding Tile takes the common historical device-copy guard.

Use one shared edited session. Select old (twice as independent timing
labels), merged, fixed and any partial replacements *outside* the timer.
The second old label measures A/A noise from calls to this same session.
Other sites stay old. Run the unmodified model in a separate stock session
with the same external input values and shared preallocated output
addresses. Stock is a check of the adapter cost and output, not a PR
endpoint. Stock profiling and stock latency refer to ORT 1.22.0.

- Before timing, sample all sites with stream-ordered device copies from
  the callback on a diagnostic run. Require exact agreement with an
  independent repeat and across endpoints. For the model require finite
  outputs, full equality across historical arms and a match to the original
  session within 1e-4 + 1e-4 × absolute reference for floating values,
  equality for integral outputs. Report exactness separately. Repeat
  checks after timing for every scope. The experiments are invalid if
  the historical implementations disagree. Check dynamic output shapes.
- For each geometry in each process take the first observed request
  for local replay. Verify that each site's input digest stays the same
  for the other requests. Recreate the exact captured data and the same
  alignment, use guarded outputs and check launch structure. Measure a
  graph with one operation after 256 MiB scratch, 31 paired blocks after
  warmup. Also capture 32 successive calls with the same buffers and
  no scratch to estimate steady-state cost with finer event granularity.
  All four labels in both modes use separate graph instances. Dividing the
  latter time by 32 estimates a repeated-operation cost. It is not a time
  for an isolated cold launch.
- For model trials, randomize the order of all request and geometry pairs.
  Use three warmups per arm before 21 paired blocks, shuffling all arms in
  each block. Measure host monotonic time through a synchronized return from
  the complete bound session run. Exclude model loading, compilation,
  tokenization, creating bindings, allocating external buffers and data
  inspection. Include internal copies, kernel dispatch and CPU nodes.
  No added cache eviction. No stream callbacks or data copies for recording
  buffers during timed runs.
- Use paired medians within each case. For model times take request
  medians with exact percentile resampling over the seven request clusters
  within each process. The middle rank distribution is binomial for the
  odd sample size. Require both later processes to support the same
  material direction beyond 1% with old/old median drift under 1% in both.
  Distinguish a bound inside ±1% from unresolved effects. The single
  scratch-evicted local call uses J's two-process, 20% rule. Count
  non-expanding controls separately. Also report the 32-call timing,
  two-microsecond floor and simultaneous sensitivity. An observed
  difference between local and global effects cannot itself identify
  a device mechanism. Ratios and additive local projections are paired
  on the same workload, baseline and replacement set.
