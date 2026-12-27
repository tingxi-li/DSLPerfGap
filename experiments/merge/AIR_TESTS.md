# Can a unit test expose the top-p slowdown?

This is post hoc. The first bridge run showed different magnitudes on the
Git dispatch and the release extraction at batch 99, vocabulary 32000,
p = .5. It also showed a change of direction with the distribution. Hold
fixed the data, buffers where possible, clock, process and version.

1. Load exactly the Python body of the merged [scalar unit test](https://github.com/flashinfer-ai/flashinfer/blob/b418bc3fa381e9351a4f48d33a8618240b071c6f/tests/utils/test_sampling.py#L425-L448)
   and recover all three decorators. Run the 36 cases, each separately
   on each of the two Git dispatchers via the thin AIR.md adapter.
   This retains the seed (42), generator, reference and assertion.
   Only the import interface and pytest parameter invocation are replaced.
   Keep every failed assertion. The PR body was already visible. A test in
   source is no proof of execution by the project. Time graph replay of
   the same two operations and A/A with evicted preparation, 31 randomized
   paired blocks each. Check graph results against the unit-test outputs
   and the comparison tolerance in AIR.md. Report all 36 cases, separating
   vocabulary 111 (fallback) and p = 1. Do not time the oracle as a kernel.
2. For the disputed shape run a crossed comparison of the released old
   and new and both Git variants on the **same probability tensor**. Use
   the original 31 distinct per-process release seeds for normalized
   uniform data and match the seed for Gaussian logits then softmax. Also
   repeat with seed 42 held fixed. All four calls and a Git old A/A
   in the same randomized paired block. Contrast within source, and Git vs
   release at the same version, using CUDA events followed by an explicit
   synchronization. Use both ordinary calls (including GPU time spent waiting
   on host code) and CUDA graph replay. Clear a 256 MiB scratch tensor
   outside each interval. Three warmups. Check the first ten blocks in
   full against an independent sort-based reference as in AIR.md.
   Retain the old Git adapter and both workspaces as implemented. Host APIs
   and source variants can differ. A residual cross-source discrepancy at
   equal inputs is descriptive, not attributable to a single instruction.
3. Three fresh processes with new seed groups for the resampled comparison.
   Use the primary 1.20 label on two confirmation processes separately by
   version pair and timing mode. Require A/A within 5% or 2 µs in each
   confirmation as a sensitivity. For fixed seed 42, all values conditional
   on one input, even across processes. The original pass-0 and held-out
   outcomes remain unchanged. No PR additions.
