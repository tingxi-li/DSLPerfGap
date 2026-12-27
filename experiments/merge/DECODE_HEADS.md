# M2e. Which head geometry changes the price of empty partitions?

This diagnostic is motivated by the process-zero [M2d](DECODE_SPLIT.md)
results. At length 65 and with the other dimension held at 64, extending
the reduction cost more than increasing the number of first-stage
programs on Qwen2.5. On Qwen3, the latter cost more. More than one
geometry parameter differs across the two models. Hold **the mathematical
attention outputs for the original 14 heads** fixed to isolate the effects
of head replication and dimension padding. No new PR, request or model.
No claim that a converted model is run or that observed costs are due
to an individual hardware event.

## Matched inputs

15 VCSum documents from the Qwen2.5 measurements in M2d. First-layer
queries after positioning, K and V with final write, total lengths
64, 65 and 256, batch one, single query token, FP16, page size 64. Reuse
the process allocation, match original hashes of inputs, token prefix,
cache and outputs. Reference the original SDPA context. For each:

1. H=14 query heads, K=2 KV heads, head dimension D=64. Original geometry.
2. H=16. Repeat the last query of each of the two groups of seven once.
   In group order the mapping onto original query heads is
   0,1,2,3,4,5,6,6,7,8,9,10,11,12,13,13. Remove the two copies on output.
3. With H=16 vary K over 2, 4 and 8. Replicate each of the two original
   K and V heads contiguously one, two or four times. Each original query
   still attends to exactly the same data. The grouped-query ratio changes
   together with this representation. No other heads carry new information.
4. Cross K with D in 64 and 128. Extend all vectors to D=128 by adding
   zeros and keep the original scale 1/8. Check the additional value
   coordinates stay zero. The 16/8/128 geometry has the query and KV
   head counts and dimension of Qwen3 but none of its model-specific
   input values. Growth in work per head and change of the logical
   location of the reduction metadata are both part of the width effect.

At a given length all shapes and experimental arms reuse the same base
addresses for Q, K, V, workspace and output. Materialize the assigned
buffers before the sweep. Compare two layouts separately. **Compact**
matches contiguous tensors at each shape. **Fixed** holds all physical
strides at their 16/8/128 values, including a workspace pitch of 130
floats per partial result. Unused coordinates outside the logical shapes
are poisoned or carry a sentinel and must not affect the output. The
logical width of the vectors still changes. The two scalar metadata
values must follow the logical D, as in the kernel. Hold the paged block
table, query scale, number of pages, page order, and sequence length
fixed within each group.

## Intervention and checks

The actual LMDeploy [#3510](https://github.com/InternLM/lmdeploy/pull/3510)
selector must return 64 on every shape. Capture the historical pair
of kernels as in M2d. For G launched programs per KV head and R
reduced terms, time all combinations of G=4,64 and R=4,64, plus
G=8,16,32 with R=64. Keep the first-stage map at S=64, prefill neutral
metadata of non-launched partitions as in M2d. Use duplicate captures
at 4/4 and 64/64. No replacement of the numerical kernel body.

Require the output of each arm, including every final timed call, to
agree exactly with the historical direct 64/64 call on that shape.
Check both unaltered heads and copies, guards, metadata, untouched inputs
and padding. After removing padding and duplicates require the projected
output to pass the M2d relative error criterion against both original
landed attention and SDPA. Record the fraction exactly equal. Require
both layouts to agree, and the 14/2/64 anchor to reproduce the original.
Exclude any failing settings and affected contrasts.

## Analysis fixed before the measurements

One untimed preflight per length and three fresh processes. Per document
randomize all 14 shape/layout choices and nine arms in each of 31
blocks. Restore input, pressure sweep 256 MiB, replay once untimed and
time a single graph launch containing 16 linked copies. Divide by 16.
All inputs and the prefix were prepared outside the interval. Save
the output after the event. No subtraction of stand-alone event times.

For each setting label the paired difference **B = T(64,4) − T(4,64)**.
Positive means extra launches cost more than extra reduction terms,
relative to the shared 4/4 reference. This is also the difference of
their marginal effects at the shared 64/64 endpoint, so an interaction
does not require choosing one reference arbitrarily. Compare this value
between the three KV counts holding D and H fixed, and between widths at
every K holding H fixed. Compare 14 to 16 at 2/64 and the original to
16/8/128. Compare layouts within every geometry. Record the individual
grid and reduction effects at both levels of the other factor, their
interaction, and G sweep at R=64. The two extreme arms have independent
duplicates. Retain all duplicate choices in the envelope.

Use within-block differences, request medians, process medians and the
average over confirmation processes 1 and 2. Intervals enclose every
one of the ten confirming requests, as in M2d. Require the full range
to exclude zero, then separately to exceed ±0.5 microseconds. Apply the
same 5% and 0.5 microsecond joint drift veto as M2d to either endpoint.
Present the two layouts separately. Varying K also changes data volume,
addresses of individual heads, grouping and scheduling. The interventions
establish the effect of representing identical attention with a different
geometry on these histories. They do not identify which memory level or
resource is responsible, or estimate server latency.
