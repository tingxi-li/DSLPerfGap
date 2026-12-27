# K4. Does the same input trigger a regression in two GroupNorm changes?

This is a mechanism study of [PyTorch #46170](ATEN.md) and
[Liger #1112](GROUP.md). We decided to run it after the first K process
and all three Liger processes. The two repository changes already count
in their respective frames. These are paired settings, not new PRs.

## Requests and fixed predictions

- [Panel](joint_grid.csv) of 127 inputs, each evaluated with both
  [PyTorch](https://github.com/pytorch/pytorch/blob/a87a1c110342dff912963aac1d8095878c79f914/aten/src/ATen/native/cuda/group_norm_kernel.cu)
  and [Liger](https://github.com/linkedin/Liger-Kernel/blob/dea3a772e18bb2610341f7bd9e7ecb1284bec023/src/liger_kernel/ops/group_norm.py)
  before/after pairs. Use common contiguous NCH input, identical
  gamma and beta, and epsilon 1e−5. Keep each repository's own baseline.
  Check output, mean and inverse standard deviation against independent
  FP64 two-pass moments with K thresholds for each dtype. Keep failed
  numerical checks, exclude affected contrasts and count them explicitly.
- First 96 shared edge cases. Hold 12 groups, batch 16, C/G = D in
  {1, 4, 16, 64}. For group width W = D × H near 256, 512 or 1024 test
  FP32 and FP16. For 8192 and 16384 test FP32. At each center B choose
  H = B / D plus −1, 0 or +1. The left edge moves from B−D to B, the
  right from B to B+D. Add 24 cases at B=512, D=16 and batch in
  {1, 4, 64, 256}. Siblings share input prefixes and affine values.
  Match the initial K screen exactly on seven more cases (including
  the rank-two anchor and two sets of three). Those requests do not
  share input prefixes across sizes. Match K digests.
- Focus of the paired comparison is **which side of an edge** changes
  which execution choice. In the PyTorch merge W<512 selects 32 threads,
  all other sizes 512. The parent always uses 512. For Liger, the
  smallest enclosing power of two changes on the right in both endpoints.
  Hypothesize a PyTorch penalty at W just below 512. Expect forcing 512
  threads to reduce it, and forcing 32 at W=512 to reintroduce it.
  Predict that these two changes will disagree on some alarms. Only
  Liger should change its default tile on the right. Small inputs need
  not show the Liger regressions seen at large widths. B=256 and B=1024
  are controls for the 512-thread threshold. In the PyTorch parent
  H=256 itself selects a different final kernel. Record this separately.
  No claim that shapes alone determine effects.

## Interventions

Capture one CUDA graph per variant. Independent old, duplicate old and
new for each PR. Retain the original binaries and observe launches before
timing. For PyTorch, in five additional captures of the new forward,
[set only the x block size](https://docs.nvidia.com/cuda/archive/12.8.0/cuda-driver-api/group__CUDA__GRAPH.html)
of its moments kernel to each power of two from 32 to 512 before graph
instantiation. Check the five original arguments, grid, dynamic memory,
kernel identity and all remaining launches. The kernel explicitly takes
one path for a single warp and another for larger blocks. This intervention
includes that branch, loop work and summation order, with no claim about
individual instructions. For Liger, as in the earlier mechanism study,
force the new compile-time tile to B or 2B. This can change code generation.
Require identical outputs to the unchanged version whenever the selected
geometry matches. Preserve input buffers and padding, poison all outputs
and check replay agreement.

## Evidence

Use three new processes with independently generated inputs, a shuffled
shape order, 31 paired randomized blocks per condition and label,
warmup, and the original A100 stack. Primary is one replay after
256 MiB cache preparation. Secondary is the mean per replay across eight
submissions after a single untimed replay using the same buffers. Do
not interpret the latter as isolated kernel time. No host dispatch is
in either graph. Analyze each mode separately.

For each contrast require validity across all three processes. Confirm
harm with both later lower limits >1.20 and gain with both upper limits
<1/1.10. Also report A/A, a strict floor of 2 µs, and simultaneous lower
bounds across all conditions, contrasts, directions, modes and later
processes. Check both old/old and matching geometry/new. Summarize
alarm intersections on the 96 main inputs, separately on the 24 row
controls and seven repeats. Compare differences in PR penalties across
neighbors descriptively. Derive intervention evidence from pairings
within the same input.
