# L. Forward operators outside K

## Sampling frame

Apply [the same first-parent ledger](aten_frame.csv) at the pinned
PyTorch revision, independently of K's three operator families, to these
ten paths under the CUDA directory.

- Indexing.cu, IndexKernel.cu, ScatterGatherKernel.cu and Repeat.cu
- SummaryOps.cu and ScanUtils.cuh
- DepthwiseConv2d.cu, GridSampler.cu and DilatedMaxPool2d.cu
- TriangularOps.cu

The ten paths are purposively sampled after inspecting the change titles
and diffs. All 33 matches, their landing identifiers and exclusions are in
[lanes_scope.csv](lanes_scope.csv). Include targeted NVIDIA forward
implementation speed changes. Seven changes by six author IDs remain.
Reverts and withdrawn versions of the combined gather reland count zero.
We include one gather entry point, one cumsum entry point and one FP32
histc entry point in the respective multi-operator changes. We omit other
operators, gradient kernels and shared infrastructure. Release on the first
parent path is evidence of landing. The public PR API merged flag was false
for these records. Neither acceptance by a specific maintainer nor a prior
CI pass is assumed.

[Revisions](lanes_revisions.csv) fix each first parent and landing,
including per-source hashes. [The extraction](lanes_extract.py) retains
device code, host dispatch and launch geometry of each path, with new
private bindings to the fixed ABI. For cumsum use only the 2-D innermost
path for at least two rows with FP32 addition. Omit the unrelated CUB
include and one-row dispatch. Bind the original repeat index generator with
Int64 cumulative offsets as inputs. For gather pin the loop and memory
access headers and the new helper at the corresponding revisions.
For FP32 histc include output zeroing, the free memory check on the old
path and scratch allocation inside the operator. For depthwise convolution
pin both kernel dimensions, including rectangular filters. No code in the
installed wheel is replaced. These normalized forward comparisons
condition on a common compiler and supporting runtime.

## Developer evidence

[The examples](lanes_examples.csv) reconstruct 88 entries including four
duplicates and two proxies. Use [the extraction script](lanes_evidence.py)
on a JSON object of public PR records indexed by number to repeat the
source audit. [The ledger](lanes_evidence.csv) records links, source
digests and assumptions. Two PRs give timing tables with direct shape
and precision evidence, two tables require assumptions and one script
times a longer pipeline. Separate these from the two synthetic anchors.

- [43354](https://github.com/pytorch/pytorch/pull/43354) gives no
  dimensions. Use 4096 sources with 256 repeats each as a synthetic
  stress condition. Skip training.
- [97090](https://github.com/pytorch/pytorch/pull/97090) gives 12 float
  histogram timings. Follow the table at both input lengths, the code's
  uniform range or its first 1%, and bounds 0 and 1. Keep the 2^26
  one-bin case and enforce exact counts even above 2^24.
- [103314](https://github.com/pytorch/pytorch/pull/103314) gives 12 A100
  shapes including the two 2,048,000,000-element matrices. Use FP32 with
  exact, integer-valued prefixes.
- [115013](https://github.com/pytorch/pytorch/pull/115013) gives 32
  entries. Keep rank, diagonal, in-place use and data type, deduplicate
  for admission and check weighting by occurrences.
- [125362](https://github.com/pytorch/pytorch/pull/125362) gives 14
  shapes and two precisions in both before and after tables. Assume no
  bias, unit depth multiplier, unit stride and dilation, zero padding,
  and NCHW. Invoke the ATen depthwise forward directly. A higher-level
  frontend can choose a different backend.
- [151917](https://github.com/pytorch/pytorch/pull/151917) has a 3-D
  correctness example, which we test separately. Use a synthetic dim-0
  FP16 lookup of 8192 rows from a 65536 by 256 matrix as a speed anchor.
- [152380](https://github.com/pytorch/pytorch/pull/152380) provides a
  repeat-interleave benchmark. Reconstruct the 24 by 192 by 156 CPU
  normal array cast to BF16, the CUDA draw of 24 repeats in [100,1600)
  with seed 42, and Int64 or Int32 lookup. Measure the final index_select
  stage. Input generation and index formation remain outside timing.
  Avoid the script's throughput numerator by comparing latency.
