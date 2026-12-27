# GroupNorm boundary and specialization controls

The previous A100 pilot identified a GroupNorm reversal and a large cliff
between lengths 4096 and 4097 with four channels per group. Revisit the
actual Git modules and test targeted explanations. This is one previously
seen change.

* Inspect first parent and merge of [Liger #1112](https://github.com/linkedin/Liger-Kernel/pull/1112).
  Read the seven forward speed configurations for Liger at both revisions.
  Replay both original modules on one GPU, one stack, FP32, M=128, H=512,
  four channels per group, eps=1e-6 and C=32,...,2048. Use forward inference
  only. Measure with the original Triton timer and horizon (500 ms), and
  with interleaved CUDA graphs. The archived data use different GPU names.
  Do not compare their historical times or infer a maintainer gate.
  Check whether geometric-mean speedup >=1.1 and no input exceeds ratio 1.2
  in all three processes.
* Fix M=16 and 12 groups. Cross 1, 2, 4, 8, 16 channels per group with
  boundaries of 4096, 8192, 16384 and 32768 elements per group. Sample the
  per-channel length at boundary / channels plus -1, 0 or 1. Keep the same
  random prefix for each row and the same random affine parameters within a
  triple. Adding one element to H adds C/G elements per group. At fixed
  group width the element count per group is identical across groupings.
* On Git modules, force the smaller or larger block at **each** input,
  retaining the existing masked loop. Force this for both old and new.
  Distinguish the effect of changing the launch from other changes in length,
  alignment and code selection. Record static registers, spills, block size
  and PTX, without inferring a dynamic transaction or occupancy count.
* Separately specialize the total group length, channels per group, both,
  or only the divisor (elements per channel) in the new kernel. Vary no
  other code. This is a set of explanatory interventions. It is not an
  implementation recommendation for unbounded dynamic workloads.
* Verify all visible outputs against the before implementation and a
  PyTorch reference with FP32 elementwise tolerance .0001*(1+abs(reference)).
  Include all statistics from the raw function and check the input view.
  Three fresh processes, randomized 31 paired graph intervals after 256 MiB
  prep or immediate repetition, and a separate old A/A capture. Times exclude
  graph preparation and compilation. Treat model results separately.
