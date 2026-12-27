# Controlled follow-ups on a selected set

These exploratory experiments follow pass-0 alarms. Never add new cells to
the released denominator. Record every executable change and the assumptions
of each isolation. No runtime hardware counters. For all repeated graph calls
use 31 paired blocks, randomized order, A/A graph, evicted or immediately
repeated. Check actual results as well as timings. A screen can represent an
interface overhead, a deployment risk, or a measurement artifact.

* TensorRT-LLM #6818. The extraction builds at -O3, without an explicit NDEBUG.
  Measure its normal event path, the same source with a host predicate probe,
  and a release-style NDEBUG build. Separately run the same binaries with
  CUDA_LAUNCH_BLOCKING=0, recognized by the wrapper as explicit opt-out.
  Also capture calls in graphs (host check sees capture). Distinguish a change
  in the time of the complete operation from sync-free kernel timing. Do not
  infer a problem in the project's production build from the default extraction.
* vLLM #20331. Read width 16 in the reduction, unchanged store path. Compile
  read widths 1, 4 and 8, leaving the quantizing write at width 16. Vary
  element count, dtype, symmetry and starting address. Keep input values
  fixed for the address tilt. Alignment also affects the common second pass,
  so use the before/after contrast within each alignment. Inspect static
  cubin resource counts and count active threads analytically (no achieved
  occupancy claim). Require exact quantized values, compare all other outputs
  and report any tolerance failure.
* vLLM #13321. Fix 8 experts, top-2, group=128, asymmetric packed INT4,
  FP16 activation, up projection. Cross M in {1,8,16} with N and K in
  {128,512,1024}, all inside the PR's M*topk/E<=6 guard. Add two released
  pathological inputs. Keep the upstream config heuristic. Its atomic target
  requires cleared output. Primary Graph timing includes an identical
  zero-fill in both arms. Also measure with separate untimed resets for each
  invocation so accumulation cannot contaminate the kernel-only contrast.
* FlashInfer #4733. Sweep aligned hidden widths across multiples of 2048 with
  both low and high token counts. The static work of the old scalar epilogue
  is d % (8*threads) per row despite the vectorized pass already covering d.
  Compare the original and new launchers, a cap-only launcher without
  launch_bounds, and all three with only the redundant tail removed. For a
  tail-free width this is a negative control. Outputs may be written twice in
  the released code. This analysis neither asserts defined race semantics
  nor introduces the follow-up #5013 as a newly discovered repair.
