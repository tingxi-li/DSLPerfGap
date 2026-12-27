# Mechanism study following the #2752 screen

The released-task screen suggested a loss at batch 99, vocabulary 32000
and p=.5 even though all eight table-sized inputs won on A100. This is an
exploratory follow-up on **one** selected PR. It adds no prevalence sample.
Use the Git first-parent and merged dispatchers from FlashInfer
[#2752](https://github.com/flashinfer-ai/flashinfer/pull/2752), default
is_deterministic=False with the published workspace sizing, compiled once
on the same hardware stack. The 2048-category small-vocabulary fallback
does not apply to our input sizes.

1. Bridge two discrepancies at once, then distinguish them. Replay the original
   8 reported and the 4 additional released parameter tuples on Git dispatchers
   with normalized uniform inputs as in the release and softmax(random normal)
   as in the PR. Use the event backend from the merged testing utilities with
   the PR's time targets (100 ms dry run, 1000 ms measurement). Report median
   times for this replay and compare matched CUDAGraph replay with fixed
   preallocated buffers. The Python binding uses TVM FFI directly. This does
   not reproduce the exact project installation, language overhead or GPU in
   the original report. Apply geometric-mean gain >=1.1 with no row >1.2 to
   the eight reported tuples. Require 3 runs for a stable reported-grid win.
2. Follow the #2752 probe with a controlled factorial experiment on Git kernels.
   Hold the generated probability tensor fixed while changing p among
   .5, .8, 1.0. Cross row count, vocabulary and probability distribution.
   Vary only the grid's blocks per row in the merged host launcher for selected
   cells, keeping the device kernels unedited. First use the instrumented
   target with override disabled, then force fixed settings. Record the
   host's computed block count, never infer achieved occupancy. Timing uses
   the common paired graph scheme. p=1 is an API fast-path test. A system may
   skip this operation altogether when sampling is disabled.
3. Compare synthetic evidence with real model probabilities and cached
   one-step inference. Report distribution fidelity, top-1 decisions, variation
   distance, model overhead and raw latency together. Exclude token sampling,
   network overhead and the prefill step. The target is the cost of explicitly
   requested top-p renormalization in a fixed model pipeline.
4. Keep the step-1 admission test and the step-2 explanatory controls separate.
   The per-process paired 95% intervals for the graph runs are conditional on
   fixed inputs. Pointwise intervals over repeats of one input cannot estimate
   between-request variation. Require floating checks on all probabilities,
   also record strict bit and support equality. Report correctness failures.
