# Published grids and matched controls for reductions

Exploratory, after seeing pass 0 of history, including first-axis warnings for
#952 and #12859. No change to primary labels, strategies or proxy coding.

* public_reductions.csv transcribes all speedup cells of the
  [#952 attachment](https://github.com/user-attachments/assets/99a53659-a68c-46a1-b27e-b4e097c2e759)
  and [#12858](https://github.com/flagos-ai/FlagGems/pull/12858) and
  [#12859](https://github.com/flagos-ai/FlagGems/pull/12859) tables. Same 17
  shapes with axis 1 for rank > 1, else whole tensor, and listed dtypes.
  FP32 4096 × 4096 in #952 matches the shape and dtype in the main screen.
  The main test used shifted permutations. These tables use PyTorch as
  reference, not the pre-merge revision.
* Repeat all rows using floating normal inputs and CPU-generated Bernoulli
  1/2 for bool, with old, new and torch. Require exact outputs. Triton
  do_bench median in kernel mode, 12 ms warmup and 18 ms rep for the two
  logical reductions, matching the commands in those PRs. For #952 use
  its checked-in defaults of 1000 and 100 ms, actual arguments unknown.
  Use the original direct operator with its own namespace selected outside
  the timer, without ATen interception. Record invalid cells. Compare
  ratios versus both references, with arithmetic and geometric means,
  individuals and worst case. Treat these as benchmark reconstructions.
* Remove wrapper overhead as a separate contrast on the same tensors via
  CUDA graphs. 31 paired blocks in each of two regimes (256 MiB scratch
  fill and immediate repeated invocation) with an independent old capture.
  In all analyses use only numerically supported comparisons. Report the
  1.10 geometric-mean and no >1.20 alarm rule alongside the original
  one-point screen. Three processes per PR. Confirm a slowdown only
  if both other processes have a lower 95% paired bootstrap bound >1.20.
* At six FP16 sizes (indices 2, 3, 10, 11, 12 and 16), also use one
  decisive value (nonzero for ANY and zero for ALL) per output, at the
  first or last position. Also move the last 1/8 to every eighth column
  without changing the number of late hits, hit positions in aggregate,
  per-output result or layout. Compare with fully resolved and never
  resolved tensors. The old and new APIs see exactly the same data.
  The separate logic experiment tests the break and mask directly.
* For #952 hold values, shape and code fixed and intervene on column
  tiling. For a non-inner reduction [M,N,K] the old grid has
  ceil(M/BLOCK_M) × K programs. New has M × ceil(K/TILE_K).
  Use M in {1,4,16,64}, N in {4095,4096,4097}, K in {64,128,256,512}.
  Also take the neighbors of the column-width boundary 128 at M=1,16
  and N=4096. Recompute defaults from the original NVIDIA heuristics
  and invoke the same JIT function with explicit constants. Cross-check
  with the untouched public entry. Change TILE_K to 1,4,16,64 holding
  TILE_N at 512 and num_warps at 4, plus 128 at TILE_N=256 as a check.
  Compare 2D leading-axis and 2D last-axis reductions on the same
  permutation columns for M=1. Exclude transpose setup in this local
  contrast. Record graph and A/A intervals and analytic grid counts.
  Changing TILE_K also changes coalescing and per-program resources.
  These experiments cannot individually identify each hardware effect.
