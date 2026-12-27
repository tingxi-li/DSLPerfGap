# 8K follow-up. Which side explains an apparent twentyfold slowdown?

Designed after all three operator runs of [LONG](LONG.md), before
completion of the corresponding full-model runs. At 8192 query tokens the
whole #16828 attention call took around 20.5 times as long as the parent
at 32/32/64, but only around 1.03 to 1.06 at the other three geometries.
The latter observations need not imply a better new implementation.
The parental implementations have quite different absolute times.
This follow-up uses the same A100 environment and historical files.
It adds no PR, label or version comparison of a compiler.

## Controlled inputs

Use batch one, FP16, 32-token consecutive pages and an empty history.
Full lengths 2048 and 8192. Include every combination of H=16 or 32
query heads, 1, 2, 4 or 8 queries per KV head, and dimensions 64 and
128. This factorial design includes all prior 8K geometries. Draw the
original 16/2/64 queries, keys and values once per process, use the same
prefixes, and preserve their mathematical outputs in every representation.
Repeat each query H/16 times and each K and V head (H/ratio)/2 times.
Pad all three with zeros when D=128 and keep the 1/8 softmax scale.
Measure the real additional representation and work per head. Use one
dense FP32 causal reference computed on the original 16/2/64 geometry.
Check each copy, the additional coordinates and the projection back to
the original heads. These are controlled inputs, not an inference model
with a different number of heads.

## Comparisons

Keep the cache writes and V1 adapters of #16828. Include duplicate
historical endpoints. On the old path repeat the query-height and
cache-loop unroll controls from [PREFILL](PREFILL.md) both separately
and jointly. Crucially in full prefill there are no cached tokens to
consume. A change from a hint on an empty loop would still be an effect
of a code change, but could not be the cost of iterating over actual
cached history. Check the static launch and compiler metadata.

On the landed path, only vary the key and value cache's *last stride*
information (two binary factors), and separately test the causal bound
from LONG on both the original and doubly specialized variants. All
strides remain one at the last coordinate. The two-stride substitution
follows the public source edit in
[01c2233](https://github.com/vllm-project/vllm/commit/01c22335baa03dbbc3ae662c76a089ff1c5b5742).
Do not classify the motivating change as a new sample. Use neither a
different compiler version nor a performance comparison across builds.
Record each substitution and actual JIT code digest. Include static
resource metadata only, with no interpretation of dynamic events.

## Validation and decisions

First run every case untimed. On each arm and width require finite
results, exactly matching duplicate captures, correct copies, zero
padding and projected relative L2 no greater than 0.002. Check the full
captured results against the direct calls before and after timing.
Exclude both widths of a pair from the mechanism comparison on any
failure. Preserve fidelity indicators and failed hypotheses.

Three fresh processes. Within each length, head count and sharing ratio,
shuffle both widths and all arms in common randomized sweeps. Use 21
blocks as in LONG. Apply the 256 MiB scratch sweep before each whole
operator graph and time a single invocation. Use paired differences,
ratios and percentile bootstrap intervals within each process with
the same 5% and 2 µs joint drift check on both old and new duplicates.
Require confirmation processes 1 and 2 to agree on >1.20 and <1/1.10
as before, with the outer envelope over both choices for either endpoint.
Show median per-process estimates and the intervals. No population
inference, speed threshold optimization or inference on the cost of
selection.

For each matching pair compute in every sweep r64 = new64/old64,
r128 = new128/old128, and the ratio r128/r64 =
(new128/new64)/(old128/old64). Also use the new minus old absolute
differences and their difference over widths. Repeat each new control
versus new and versus old, each old control versus old, and original
new versus each old control. Record interaction of the two stride choices
using paired differences of differences in time, and interaction with
the causal bound. The time changes of individual arms identify the side
sensitive to representation. A shift in relative performance is not a
direct measure of how much of a real model's change was due to a head
dimension.
