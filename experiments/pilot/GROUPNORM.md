# A PR with an observed workload reversal

Added after the A100 run 0 GroupNorm screen. The published H100 measurements
were already visible. This is a targeted diagnosis, independent of the two
fresh runs used to label the main external experiment. Run it whatever
happens in those repeats. The goal is to test a possible consequence in a
real pretrained network. The network is an integration of the extracted
pair. It is not known to use this library in production.

## Fixed inputs and one change at a time

Use [Liger-Kernel #1112](https://github.com/linkedin/Liger-Kernel/pull/1112)
as extracted in [SWE-KERNEL-BENCH](https://github.com/IBM/swe-kernel-bench/tree/d3c2fb0179f9de8ab242b6b83eeb4da96a1797b1/src/swe_kernel_bench/entries/linkedin_Liger-Kernel/1112/e0).
Both arms use the same reduction and launch policy. Only the affine loop
changes. Time the complete wrappers using CUDA Graph replay, randomized
blocks, repeated inputs and 256 MiB cache preparation separately. Repeat
with a fresh seed in a second process. Compare Y, mean and inverse standard
deviation with the original Triton results, retaining exact checks and the
upstream numerical checker.

* Replicate the screening development workload and the large-hidden test.
  At B=16, C=48, G=12 vary only per-channel length H across powers of two
  from 512 through 16,384, the first value beyond selected boundaries and
  some intermediate lengths. Hold H=8192 fixed and change only B.
* Track the block size, launch parameters, registers and spills reported
  for each compiled Triton kernel. Test upper bounds on the block size,
  more warps and specializing both shape arguments. A cap can alter
  reduction order. Compare it separately on both sources. These changes
  are diagnostic. Correlation with resource use alone cannot demonstrate
  the mechanism.

## Forward calls

Use [timm ResNet-50 GN](https://huggingface.co/timm/resnet50_gn.a1h_in1k)
with the released weights, FP32 without TF32, contiguous NCHW and the
network's own epsilon. Use 224 and 288 pixel crops with the corresponding
recommended preprocessing. Shuffle the 320px validation split of
[Imagenette](https://huggingface.co/datasets/frgfm/imagenette) deterministically.
Use ten batches of sixteen distinct images per run, disjoint across runs.
For B=1 take the first image of each batch. The same images are used for
both crop sizes. Reserve extra images for setup. No accuracy claim.

* Compare the original and changed Triton implementations at the first
  GroupNorm alone, after convolution with the actual weights. Check
  isolated random and real tensors, the stem through pooling and the
  complete classifier. Leave the remaining 52 normalizations as stock.
* Also run the original and changed versions at all 53 sites, and a
  preselected shape guard that keeps the old loop when the group has
  more than 8192 elements. This limit is an exploratory hypothesis
  based on the observed slow case. Freeze it before the sweep and model
  tests. Report stock PyTorch separately. The maintenance comparison is
  between two versions of the same library, at identical coverage.
* Include separate A/A captures. Interleave nine blocks of full graphs
  per batch, omitting host preprocessing, copy and capture. Report paired
  request median ratios and 95% bootstrap intervals. Keep the same 1%
  practical budget and two-run A/A check as the main inference study.
  Require changed and original Triton outputs to agree exactly, including
  logits. Check logits against stock with finite values and relative L2
  at most 0.002. Track top-1 changes separately. Do not replace the main
  screening decision or count individual sites as independent PRs.
