# Follow-up on compiler versions

Added after inspecting the historical machine configurations, the first A100
reductions and generated CUDA. This is a mechanism study. The cases and
repairs were informed by earlier measurements. They cannot validate a detector.

* Use the two TileLang package versions listed in
  [MACHINE_SETUP.md](../MACHINE_SETUP.md). Hold the host, GPU, driver, PyTorch,
  Triton and NVCC constant. Each wheel also brings its own TVM, headers,
  vectorization decisions and runtime. Draw conclusions about the compiler stack,
  without attributing effects to an individual upstream commit.
* Lower the original kernels for SM80 and SM90a on CPU. Inspect the resulting
  indexing, static ptxas resource estimates and disassembly. Only execute the
  SM80 images. Load them into a common process, run the same arguments, wrappers
  and CUDA stream, compare to PyTorch and interleave 21 replay blocks. Do this
  twice with fresh processes and seeds. Include the original fallback and
  type conversions in the respective paths.
* **Interventions.** Change just the output loop distribution in the old
  generated CUDA, retaining a recompiled no-op control. Re-launch the same
  serial LayerNorm image with 1, 32 and 128 threads as a diagnostic, retaining
  the original conversions and initialization. Compare an FP32-centered
  implementation. For logsumexp add a single layout annotation to the source
  on both versions, binding consecutive groups of four columns to successive
  threads. Confirm numerics. Compare five fragment widths at fixed shape.
* **Runtime check.** Run both wheels through their normal JIT and Python
  wrappers. Include all nine TileLang before/after pairs in the historical
  cliff set and the distinct FP32 logsumexp pair from mitigation_retime.
  Use the same A100 tuning settings on both stacks. Evaluate every output
  against its suite PyTorch reference. Include exact integer results and
  floating point tolerance and relative L2. Report errors separately from
  timing. With fixed inputs, interleave participants in each stack, repeat
  in reverse order across two processes. The second process starts
  with conv2d, then reverses the other nine cases. See CHANGELOG.md for
  the memory constraint that caused this change. Also compare the two versions of
  logsumexp with the same explicit layout. Do not pool the versions as
  devices or treat two correlated softmax paths as independent evidence.
* **Source-level writeback check.** After inspecting generated CUDA, added a
  portable source variation to the native replays. Keep the last expression
  and its rounding. Stage the result through the existing FP32 reduction
  fragment, followed by a T.copy to output. In preliminary lowerings, simply
  adding a fresh output buffer retained the serial guard in the old wheel.
* **Release scan.** Follow the two anchor versions with all available x86
  wheels from 0.1.6.post1 through 0.1.16 inclusive in this snapshot. Include
  post releases and the intervening 0.1.7 series. Lower both optimization
  snapshots, the optimized logsumexp kernel, and its one-annotation variant
  for both architectures. Build only sm80 for this extra scan. Use the
  same NVCC for all and execute the 15 releases interleaved per operation.
  Include the run-specific numeric checks. Use these to locate transitions
  among sampled releases, not to claim a first upstream change.
* The unannotated 0.1.11 logsumexp image uses thread parity to load a
  whole row per thread. Only threads 0 and 1 write, with no communication.
  Re-launch that exact 128-thread image at 2, 32 and 64 threads in the
  paired driver and require outputs matching the original launch. This
  changes concurrency and the volume of duplicated work together.
