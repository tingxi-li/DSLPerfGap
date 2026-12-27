# K. PyTorch forward normalization changes

We added this independent repository after the earlier A–J results. Path
selection follows inspection of titles, source feasibility, the availability
of public examples and their relevance to normalization and softmax. This
is a purposive replication in a fixed historical frame. It cannot estimate
the prevalence of regressions across PyTorch or open source in general.
No PR in K is selected using new A100 timings.

## Sampling and provenance

[The traversal](aten_frame.py) starts at the exact commit of the installed
[PyTorch 2.8 build](https://github.com/pytorch/pytorch/commit/a1cb3cc05d46d198467bebbb6e8fba50a325d4e7).
Follow first parents only. Screen the committer's calendar date from 2020
and the subject with the recorded regular expression, including the typo
in #46170. Compare the immediate entries in aten/src/ATen/native/cuda at
the commit and first parent. Keep [the entire directory screen](aten_frame.csv)
including unrelated and reverted changes. See [counts](aten_flow.csv).
Select changes to SoftMax.cu, PersistentSoftmax.cuh, group_norm_kernel.cu
or layer_norm_kernel.cu targeting forward speed or enabling an existing
fast path for a new dtype. Require the main CUDA implementation file on
both sides. There are 31 candidate commits on these paths and eight
included unique landing pairs from seven Git author labels. Authors
are distinguished by commit name and may not correspond to people.
The in-place count is a descriptive statistic over the directory screen.

Every [pair](aten_revisions.csv) is the actual tree delta on that history.
The GitHub boolean reported via the PR metadata connector was false for
all eight records, including [a landed change](https://github.com/pytorch/pytorch/commit/84d3df80270f79115c48c37c178b678ea1c57003).
Use commit provenance separately from platform merge flags. No assumption
that the platform shows every check passing. Exclude revert commits, the
superseded #36485 (keep its resubmission #38557), non-NVIDIA changes,
numerical accuracy changes and derivative-only work. #28204 adds a CUDA
file and routes the prior computation from elsewhere, so no in-place
GroupNorm pair. We do not sample generic reduction helpers or BatchNorm
from this screen. Repeated changes to the same path need not be independent.

## Public performance evidence

[The evidence ledger](aten_evidence.csv) records the distinction between
direct and linked tests, as well as the proxies. [All occurrences](aten_examples.csv)
are preserved. Deduplicate identical shape × dtype within a PR for the
panel and show occurrence weighting separately. Use the forward input
contracts only, with independently generated values and the common timer.
There is no attempt to reproduce a historic host stack, timing scale or
unreported PR result. The linked issue predates the optimized code.

- [#46170](https://github.com/pytorch/pytorch/pull/46170) has three
  explicit FP32 GroupNorm forward examples. The rank-two input is the
  anchor because the code has a new dedicated one-spatial-element path.
- [#107287](https://github.com/pytorch/pytorch/pull/107287) gives 51
  entries for each of FP32 and FP16 with a separate forward timer.
  Keep LayerNorm's default unit scale and zero bias for those tests.
  Anchor on the FP32 6272 × 1024 case also highlighted by the earlier
  [#67977](https://github.com/pytorch/pytorch/pull/67977).
- [#122970](https://github.com/pytorch/pytorch/pull/122970) links a
  tutorial, reporting the first and last five rows of a larger table.
  The [pinned dependency](https://github.com/pytorch/pytorch/blob/30598c162d9f4be38aa727996746bd54ea3a6d92/.ci/docker/ci_commit_pins/triton.txt)
  has [a matching test](https://github.com/triton-lang/triton/blob/989adb9a29496c22a36ef82ca69cad5dad536b9c/python/tutorials/02-fused-softmax.py)
  of 4096 rows and widths 128 × 2 through 128 × 99 in FP32. Reconstruct
  the panel from that script. Report the ten printed cases separately.
  The original tutorial checkout used by the author is unverified.
  Anchor on 12160, first printed case in the changed branch.
- [#144679](https://github.com/pytorch/pytorch/pull/144679) links
  [an issue](https://github.com/pytorch/pytorch/issues/144645) with FP32
  inputs of 4096 rows at 1020 to 1029 columns. Anchor at 1025, first width
  above the cited transition. This is a published reproduction input,
  without evidence of the performance gate applied by the maintainers.
- Four additional anchors are proxies. [#38557](https://github.com/pytorch/pytorch/pull/38557)
  uses the first FP16 performance case from
  [the earlier submission](https://github.com/pytorch/pytorch/pull/36485#issuecomment-618373782),
  keeping its ten listed examples as a separate panel. #67977 states a
  shape without a timing precision. Use FP32 as anchor and add FP16.
  [#83971](https://github.com/pytorch/pytorch/pull/83971) applies the same
  shape to BF16. [#70271](https://github.com/pytorch/pytorch/pull/70271)
  states only a batch size of 10 in an internal benchmark. Use a
  contiguous mask matching the input with 64 rows per batch and width
  768, between the two guard cutoffs. The choice of rows, width, mask
  and precision is ours.

## Fixed source adapter

Use the same installed ATen, CUDA libraries, compiler and flags for both
sides. [Builds](aten_build.py) record hashes of the exact operator, the
retained forward region, the port, all locally supplied headers and the
binary. [Extraction](aten_extract.py) keeps dispatch and the CUDA bodies
in their own translation unit. Bind a unique operator and hide all symbols.
Retain the pinned block reductions, shared Welford implementation, original
persistent Softmax and relevant thread constants. Include the old BF16
dispatch guard where used, map one removed debug macro and the THC
shuffle header to their current names, omit legacy unused headers, and
use the current owning iterator API for temporary views. The masked
fallback calls the same revision's unmasked CUDA code, with logical not
and masked fill provided by the common runtime. Use common ATen allocation,
tensor iterator and elementwise helpers. Omit framework registration,
unrelated definitions and backward dispatch. These are exact pairs of
operator changes with fixed dependencies and explicit adapter scope.
