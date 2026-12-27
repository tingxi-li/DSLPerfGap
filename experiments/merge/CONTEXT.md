# Does execution context affect the observed transfer?

A matched, supplementary analysis written after the released screen. The
results of that screen, pilot and smoke tests were already known. No
performance outcomes from the complete Git cohorts were available. Do not
treat additional contexts as independent PRs or replace the primary gate.

* Use every complete comparison in the released, history, dispatch, lineage
  and native arms (the native arm retains the #20331 fidelity check and
  multi-input gate). Pre-exclude vLLM #3. Its old per-token Python loop
  converts CUDA values for each context length and block to Python ints.
  It cannot run inside the captured region unmodified. If any other
  comparison is not capturable or valid, keep its reason, and omit the
  entire grid from the common context analysis. Do not subset by speed.
* Use one new input per case per process, with three processes. For the
  same instance compare direct invocation with evicted preparation, graph
  replay after identical preparation, and graph replay with immediate
  repetition. Preload launchers, prepare and capture all paths, including
  a second old A/A, before the timed contrasts. Randomize regime order,
  then time all three arms in random order in each of 31 paired blocks.
  Compare CUDA event times, including possible GPU wait on host submission.
  Graphs freeze host control flow. This study does not measure wall time,
  compilation, device counters or a dynamic request distribution.
* Use a fixed buffer set across contexts. Restore any changed tensor input
  outside events for released tasks, before preparing each call. This
  also clears outputs used for accumulation. In the immediate repetition
  regime, restores still separate two calls where necessary. Git comparisons
  use independent storage and fresh or overwritten outputs. Keep the same
  checkers as in their original arms. Check direct and captured outputs
  against the same first old output or independent PyTorch result on warmup
  and after measurement. Record top-level graph node types for each path.
  Do not infer amount of kernel work or hardware utilization from node count.
  Stable replay is required even when the direct call is correct just once.
* Use the same gate and independent confirmations per mode (1.10, 1.20,
  95% paired percentile intervals on both repeat passes). Report sensitivity
  to requiring the A/A median inside [1/1.05,1.05] or absolute A/A difference
  under 2 microseconds on both confirmation runs. Compare observed loss on
  the *same original failing input* separately from re-admitting and testing
  the full grid for each mode. The matched direct test reuses data and
  changes allocations, warm-up and order compared with the screen. A failure
  to reproduce at this first step cannot be attributed to graph capture.
