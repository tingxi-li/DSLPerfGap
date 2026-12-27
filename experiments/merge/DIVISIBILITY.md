# Which information triggers the GroupNorm cliff?

Exploratory, after the first GROUP.md process. With 4 channels per group,
both H=4095 and 4097 were much slower on the new kernel than H=4096. At
4095 and 4096 the default block size was identical. Forcing the smaller
block at 4097 also left a large slowdown. The new small-block binaries had
very different spill metadata. This motivates a direct intervention on
which true facts about the input the compiler can use. No compiler version
changes.

## Predictions before the sweep

The [new flat loop](https://github.com/linkedin/Liger-Kernel/blob/dea3a772e18bb2610341f7bd9e7ecb1284bec023/src/liger_kernel/ops/group_norm.py#L80-L108)
uses a stride in elements between contiguous groups and the total number
of elements in a group. [Triton 3.4.0](https://github.com/triton-lang/triton/blob/v3.4.0/python/triton/backends/compiler.py#L80-L90)
specializes integer arguments divisible by 16 under the default
[JIT options](https://github.com/triton-lang/triton/blob/v3.4.0/python/triton/runtime/jit.py#L406-L433).
For C channels per group, the full group width W=C*H equals both column
strides. The two row strides are 12*W. All five are divisible by 16 at
the center. For C=2 and H odd the row strides also lose that fact.

1. At a forced block of 16,384, four warps, and C=2,4,8, performance of
   the new code should vary periodically with H, tracking whether W is
   divisible by 16, even at lengths below the launch boundary. Predict
   distinct modes for the fixed-block **new** operation, faster at
   multiples of 16. A change in loop trip count at the boundary is still
   possible. For C=16 all W are multiples of 16. Do not predict a periodic
   contrast for C=16.
2. At the very same aligned input around W=16,384, withholding the
   divisibility of the two column strides and the scalar size should
   reproduce the slower mode. This is stronger than observing a
   correlation across input shapes or launches. On inputs where W is not
   divisible by 16 these omissions should be inert. Which of the three
   arguments suffices is open.
3. An 8-warp control tests whether the difference persists when changing
   work per thread at a fixed number of elements per program. A change in
   speed may involve several static code changes. No attribution to
   achieved occupancy, executed spills, cache traffic or exact instruction
   costs is made.

## Inputs and interventions

Use 12 groups, batch 16, FP32. For C=2,4,8,16, sweep every H within
±2*(16/C) of 16384/C. There are 64 cells, including 52 outside the H
neighborhoods from GROUP.md at this boundary. Use a common random prefix
within each C, fresh inputs per process, and a separate seed series.
Replay the native old and new, old A/A, the new with a fixed block,
the latter with all three facts withheld, and 8-warp versions of those
two fixed-block controls. At the central H, include all six non-empty
proper subsets as well. Use the JIT keyword do_not_specialize_on_alignment.
Never assert stronger alignment than is true of actual data. Keep tensor
addresses, strides, values, block size, grid and all source arithmetic
fixed within an omission comparison. Record the actual generated IR and
binary properties, including divisibility on the selected parameters.
The omission arms may have identical machine code. Retain all of them.

Check output, mean and inverse standard deviation against Git parent and
native ATen with elementwise tolerance .0001*(1+abs(reference)), plus
input invariance. Other controls follow GROUP.md, with three processes
and two preparations each. Report fixed-input paired intervals. For the
cross-H summary, separately on each side excluding the center, compare
medians of per-input times on W%16!=0 with W%16==0. This comparison is
descriptive, unpaired, and undefined for C=16. The new H values are a
mechanistic validation on an existing PR. Do not count them as additional
independent PRs or use them to train a test selector.
