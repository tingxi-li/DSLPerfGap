# Independent implementation check of the GroupNorm mechanism

Exploratory follow-up on [FlagGems #2308](https://github.com/flagos-ai/FlagGems/pull/2308)
triggered by MATCH.md. Its full measurements were known, including the
16-row FP16 result around 32768. The first Liger process and the raw code
were available when writing these predictions. Use the unchanged A100
software stack. No compiler comparison, no gradients and no device counters.

The [parent](https://github.com/flagos-ai/FlagGems/blob/f59dfeac97afcd1510863597646924c8f43d0aba/src/flag_gems/ops/rms_norm.py)
emits one program per row. Its reduction has one tile and a mask. The
[change](https://github.com/flagos-ai/FlagGems/blob/8986862adaeff8f214cfb87dabc0b767e9a6d9f0/src/flag_gems/ops/rms_norm.py)
retains this for N ≤4096 and adds a loop over tiles for larger widths.
Observe both original forward APIs, including their inverse RMS output,
under CUDA Graph replay. Use original tuning. Capture an A/A control.

In the parent JIT also replay the exact default launch, then vary two
factors. On aligned centers do a full 2 by 2 factorial at the exact same
input, output buffers, row strides, sizes, data and 4 warps.

* Tile equal to the center or twice the center. Never force a tile too small
  for the true width, since a one-tile implementation would skip work.
* Standard specialization or remove just the scalar divisibility facts of
  x stride, y stride and N via do_not_specialize_on_alignment. Do not
  strengthen any alignment assumption. Check emitted TTIR, cubin hashes
  and static disassembly. Check identity to the actual parent entrypoint.
  As in DIVISIBILITY.md, these are static properties only.

At the center also vary all subsets of the three facts at both tile sizes.
For offsets −16, −1, +1, +16 test both specialization choices and both
valid tile sizes. If a width is not a multiple of 16, withholding the
information should result in identical code. Predict that the combination
of the larger tile and no divisibility facts at 32768 reproduces much of
the latency increase of the parent on 32769. Report whether the combination
produces identical code to the actual parent at 32769. Evaluate each factor
and the interaction using paired ratios in the same block. A weaker or
absent effect of either factor in another kernel is informative. Compare
the remaining cost across widths without assuming paired requests.
Repeat at 4096, 8192 and 16384 and at two row counts (16,128). Changes in
relative speedup in this analysis are not additional regressions.

Use a shared random prefix of FP16 activations and affine weights within
each process, varying seeds across three fresh processes. Check every output
before and after measurement against an FP32 PyTorch formula and the pinned
parent using HISTORY.md tolerances (FP16 .01, FP32 .0001), plus exact pair
checks. Invalidate timings of failed arms. Use 31 paired blocks per cell
after buffer sweep and separately after immediate replay. For within-cell
contrasts show the envelope over confirmation intervals and all three
point estimates. Include the complete fixed set and original measurements.
