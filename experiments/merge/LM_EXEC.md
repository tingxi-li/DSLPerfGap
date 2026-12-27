# M. Workload, validity and decision rules

[The input generator](lm_design.py) fixes 940 distinct within-change
conditions before GPU execution. Eight anchors have 16 further held queries
each. There are 42 repository examples, one of which is also an anchor.
The remaining 763 diagnostic conditions cannot influence gate admission,
query policies or regression count. Only inference is in scope.

## Workload dimensions and checks

For all operations use the [same inputs](lm_inputs.py) in every arm,
a separate draw per process, duplicate the old arm, and check read-only
arguments after each stage. Use matching random streams for related
changes and layout or content contrasts. Record input hashes, strides
and address remainders. Use shared guarded outputs when the API takes
a destination. Keep allocations made by the original function, including
the output allocation for APIs returning new tensors. Test correctness
before capture, after graph capture and after each measurement mode.

- Routing varies token count, number of experts, concentration and
  round-robin assignments. Top-k selection is outside timing. Check the
  integer permutation, grouped IDs, span lengths and every occupied
  offset by independent sort and counts. An empty expert can have any
  empty in-bounds interval.
- Prefill varies query tiling, history, causality, head width and physical
  order. Decode varies page-adjacent lengths, batch thresholds, KV
  sharing and head/sequence order. Check every output with explicit
  FP32 grouped scaled dot products, right-aligned causal masks and
  value accumulation. Process long prompts in chunks for the reference.
- RMSNorm varies residual addition, width relative to powers of two,
  rows around the device-wide grid cap and contiguous vs views of fused
  projections. Use a double-precision reference after input-precision
  addition. Require exact residuals.
- For both preceding floating-point comparisons require finite outputs
  with absolute and relative limits of 0.002 for FP16, 0.016 for BF16
  and 0.00001 for FP32, against the reference rounded to output precision.
  Record half thresholds and the attention fixture's tighter check.
- Sampling varies batch, candidate count, support and concentration.
  Use sorted dyadic probabilities with exact unit mass. Generate the
  same random variates separately on device and locate them in FP64
  cumulative intervals with binary search. Require exact output IDs.
- Cache writing varies prefill, decode, mixed lengths, quantization, page
  alignment, head count and layout. Use random signed dyadic values with
  fixed endpoints giving exactly representable quantization. Compute
  expected packed bytes directly from the source integers. Check all K
  and V bytes, scales, zero points and untouched cache slots exactly.
  This isolates indexing and data movement on this input domain.

## Timing, confirmation and transfer

Use the [fixed environment](README.md). Log captured CUDA kernel names,
block dimensions, grid and shared memory without hardware counters. Do a
complete smoke pass. Seal the parser and analysis before formal timing.
In each of three fresh processes per PR start with the proxy, then shuffle
the other cases. Randomize timer order, arm order and capture order. Time
one replay or direct call per event pair in 31 randomized paired blocks
for each mode. The GPU graph mode is primary. Restore explicit destinations
and sweep 256 MiB before each start event. Charge the observed first-process
cost from input generation through checks and both timers, including any
unamortized JIT work. Process startup is excluded. The cost depends on
the cache state after smoke. It cannot estimate a clean-install build.

Use [L's confirmation rules](LANES_EXEC.md), including separate primary
and stricter tests, with 940 × 2 × 2 simultaneous one-sided rank bounds.
Do not time known invalid pairs. A failure of either endpoint in any
process invalidates that condition. Require the entire chosen menu and
all 16 held queries valid for admission. No substitutions are allowed.
Apply both the single target and full repository menu gates separately.
Report sampling's unsorted fixture outside the in-contract rates.

Apply the six unchanged policies in design.py. The size proxy represents
output elements for RMSNorm, selected assignments for routing, score
elements for sampling, key elements for cache operations and decoding,
and KV length times query heads times head size for prefill. Boundary
uses expert count, hidden width, vocabulary size, maximum appended length
or total context as appropriate. Path labels come from static scheduling
parameters before measurement. Confirm the specific first alarm, report
both count and observed-time budgets and reapply the frozen A–F policy.
Do not retune on M. For adjacent changes on the same path compare the
intersection at identical input hashes. Keep per-PR denominators. No
claim of independence across these related changes is warranted.
