# Preserving two interruptions in the llama.cpp comparison

The small per-branch smoke tests in GGML.md were successful. Pass 0 of
the full parameter grids ended with two aborted subprocesses. Here is
the amendment made on December 25 **after these failed attempts and
before repeating any comparison**. The first-pass console messages
and partial logs are in attempts/ggml/first. The initial runner and
analysis are in provenance/ggml0. No measurements from a partial file
enter a speed, gate or policy calculation. Keep the safety stop on
the first change in a fresh run.

* [#18930](https://github.com/ggml-org/llama.cpp/pull/18930) is withdrawn.
  At entry 12 the initial check recorded 1,025 wrong indices on old and
  duplicate old against a unique ordering at 1,025 columns by 512 rows,
  zero on new. The inputs were unchanged. Subsequently CUDA reported
  a memory access error during a call. The operation reporting it need
  not be the one that caused it. No diagnosis or test of any other system
  follows from this observation. We stop this entire change and retain
  all 19 parameter rows in the sampling frame as withdrawn. No repaired
  or nearby cases, altered oracle, selective samples or speed estimates.
* For [#28713](https://github.com/ggml-org/llama.cpp/pull/28713), initial
  direct output checks passed at entry 138. The old top-k launcher then
  aborted during CUDA stream capture of DeviceSegmentedSort. The
  [old dispatch](https://github.com/ggml-org/llama.cpp/blob/a11f57ba93797579a5d1855ee216a31f10242676/ggml/src/ggml-cuda/top-k.cu#L217-L264)
  uses a sort fallback with the chosen CUB. The graph-specific fallback
  in [argsort](https://github.com/ggml-org/llama.cpp/blob/a11f57ba93797579a5d1855ee216a31f10242676/ggml/src/ggml-cuda/argsort.cu#L80-L112)
  is conditional on USE_CUDA_GRAPH, defined by a
  [build switch](https://github.com/ggml-org/llama.cpp/blob/a11f57ba93797579a5d1855ee216a31f10242676/ggml/src/ggml-cuda/common.cuh#L1257-L1261).
  This study's existing build uses GGML_CUDA_GRAPHS=OFF. Even if some
  small cases happened to work, withhold **all** graph attempts on
  that path (multiple rows and width greater than 1,024). Keep every
  direct measurement. This means 204 direct and 129 possible graph
  observations, including 17 and 14 in the decision grid respectively.
  Use the original, unmodified binaries, external libraries, inputs,
  three seeds, case order, numerical criteria and gates. Execute the
  whole change again in three fresh processes and account for all
  failures. Omitting a capture can alter the subsequent randomized order
  of timers and launches. Each timing pair remains randomly ordered.
  Give a separate sensitivity that omits the affected change entirely.
* The temporary early exit in provenance/ggml_guard was active for
  both changes in the other two scheduled rounds. No kernel was run
  for those four skipped jobs. It changed only the command-line entry
  point. The remaining changes ran as scheduled. No source or flags
  were changed in either upstream implementation. The 26-case scan
  diagnostic and its numerical exclusions remain as specified.

Afterwards, report failures using the preserved checks. An incomplete
change cannot count as a negative, and an unavailable graph cannot be
assigned the direct result. Additional hardware keeps the same scope.
