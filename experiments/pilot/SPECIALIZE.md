# Startup cost of the GroupNorm change

This follow-up was chosen using the first of the extra ResNet runs. It
addresses the cost and mechanism of a particular intervention. It must not
alter the screening matrix, the model deployments or their measured times.

Use the 12 GroupNorm shapes and parameters actually logged at each of nine
geometries. Replay the order from each process, 108 first calls per method.
Use the old code, the unmodified flat loop, specialize the number of
elements per group alone, specialize the number of channels per group
alone, or specialize both dimensions. Use the same FP32 format, channels,
groups, memory order, epsilon and input shapes. Use fresh Gaussian input,
weights and bias shared across implementations. Require exactly equal
floating-point values (torch.equal) for each of the three outputs with
respect to the old code. Count only specializations of the GroupNorm
kernel, using the Triton in-memory cache and a digest of emitted cubins.

Use two process pairs. Each pair starts in new, temporary Triton, Inductor,
PyTorch kernel and CUDA disk cache directories. Retain those files for
the next process in the pair. First initialize Triton with a trivial
unrelated kernel and warm up input generation and the CUDA allocator.
Interleave implementations in randomized order within each shape.
The synchronized wall clock covers each actual first invocation including
lookup, compilation if any, output allocation and execution. Exclude input
creation, diagnostics, common initialization, graph capture and checking.
Charge the sum of all 108 first invocations even though some can share the
same compiled kernel. This measures a fixed workload set and startup path,
not cold machine boot time or the cost of a complete inference server.

Only on the second process of each pair, collect 21 interleaved CUDA graph
blocks after the cache preparation for each geometry and implementation.
Compare one-argument interventions to the full specialization on the slow
shapes. Use measured model-level savings from SHAPES.md for amortization.
Compute the number of round-robin cycles of nine full forwards to offset
a positive excess of first-invocation time, rounded up. Also compare all
specialization first-invocation time with zero extra library setup. A cycle
runs each geometry once. The workload mix is illustrative. A nonpositive
saving has no payback. Do not infer a complete time-to-first-token cost.
