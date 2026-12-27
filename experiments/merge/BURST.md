# Sensitivity to the immediate predecessor and repeated inner calls

This is a follow-up after examining the graph and direct results of
[the two-framework study](FRAMEWORK_EXEC.md). Preserve its decisions.
Use all 37 changes with 17 eligible core inputs, including those that
missed the development gate, and retain their public and diagnostic
examples. Omit all three invalid changes from this sensitivity. Use
three more processes per group and new value seeds. Each process
compares all three conditions in random order at the same addresses.

* Cold starts a single graph after a 256 MiB scratch write.
* Repeat starts the same graph immediately after replaying it once.
* Eight starts an eight-call graph immediately after replaying the
  eight-call graph. Divide the event interval by eight for this condition.
  Capture the same calls and check the complete multiset of launch
  descriptors against eight copies of the single graph.

All eight calls target the same outputs on one stream and receive
unchanged inputs. Compare final results after each schedule and at initial
capture, including poison checks. The event measures only one replay,
irrespective of graph size. This probes a common throughput convention
and reduces relative time quantization for short operators. It is
different from the latency of one invocation. Repeat and eight change
the recent memory workload and submission context. No cache hit rates
or saturation measurements are inferred. Do not assume the first
schedule flushes every cache.

Preserve the paired 31-block clocks, two independent confirmation
processes, numerical criteria, A/A controls and definitions in the prior
protocol. The simultaneous sensitivity uses 900 descriptors, three
schedules, two denominators, two confirmations and three one-sided
bounds. Report (i) admission and losses if developers adopt the new
schedule throughout, (ii) gains and losses on the same cases, keeping the
previously admitted graph set fixed, and (iii) which original labels
remain on the identical input. Also track the public paired examples
and whether all examples clear the gate. Repeat on the three schedules
without imposing a 2 microsecond floor, then expose sensitivity to this
floor. Do not interpret unconfirmed losses as proof of safety.

Use the unchanged libraries with the same GPU and clocks. Check files
with the archived digests. Execute experiments.merge.burst with --group
flow, soft, norm, index and top, with --run 0, 1 and 2. The separate
--smoke mode uses seed index three with no timing.
