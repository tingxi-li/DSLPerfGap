# J. Measurement contract for the additional CUDA changes

[Source selection and decisions](ORT.md) precede this contract. The
[workload menu](ort_grid.csv) is fixed before the device preflight.
The 340 primary entries have core=1. There are 580 entries overall. We
generated the semantic references once on CPU to validate shapes before
device preflight. The actual timing and comparisons use CUDA tensors.

## Source targets

[Public examples](ort_public.csv) reproduce the stated shapes and
indicated operation arguments, with no guarantee of exact inputs or
runtime. Each row is keyed by PR in the [Git manifest](ort_revisions.csv).
The public index is one-based, development example first. We use 32
examples for nine changes. The selection is based on the PR body, with
the following specifics.

- [#4233](https://github.com/microsoft/onnxruntime/pull/4233) lists three
  permutations of a four-dimensional tensor, first 0231.
- [#6376](https://github.com/microsoft/onnxruntime/pull/6376),
  [#6561](https://github.com/microsoft/onnxruntime/pull/6561) and
  [#9648](https://github.com/microsoft/onnxruntime/pull/9648) give concrete
  Tile dimensions. In #6561 the target batch is five. The repeated
  unbatched example from the predecessor is an auxiliary input.
- [#10891](https://github.com/microsoft/onnxruntime/pull/10891) gives a
  3D transpose on A100, which we interpret as 021 from the code and shape.
  Float16 is the anchor. We also test float32.
- [#11053](https://github.com/microsoft/onnxruntime/pull/11053) lists
  four general, six copy and eight batch copy tests of Tile. We retain
  all 18. We test the code at the revision, without assuming the
  comparison and intermediate implementations discussed in the PR
  coincide with the parent and merged code.
- [#11374](https://github.com/microsoft/onnxruntime/pull/11374) gives
  two GatherElements examples. We use random valid int64 indices in both.
- [#12175](https://github.com/microsoft/onnxruntime/pull/12175) describes
  Split at the final dimension of [16,32,4608] into three equal pieces.
- [#13641](https://github.com/microsoft/onnxruntime/pull/13641) reports
  two Slice configurations from XLNet, which we keep at full size.

All other anchors are representative, motivated by operator semantics and
the described purpose of each change. The dimension configurations are
explicit in [the table constructor](ort_design.py). For #2624, #2626
and #2628 choose two-dimensional expansion, nearest resize and collision-free
scatter respectively. For #3799 and #4012 use a scalar alternative and a
zero off-value. For #4753 use a non-final truncation. For #4989 and #8154
use last-axis random lookup in two and four dimensions. For #7592 and #8408
use image enlargement and spatial padding. For #8928 use a four-dimensional
permutation that changes the last axis. Do not count a benchmark claim
for these choices. As a sensitivity, substitute all listed examples for the
single anchor, requiring the geometric mean speedup to reach 1.10 and the
maximum time ratio to stay at most 1.20. No public example appears among
the 16 queries of its PR.

## Launch and validation

The [builder](ort_build.py) hashes the merged CUDA file or its parent,
the calling site, matching headers, composed translation unit and library.
Use the same release compiler, flags, target SM and CUDA libraries for
both revisions. No historical environment reconstruction. Omit framework
headers and unrelated code. [Bindings](ort_bind.py) use positive contiguous
shapes, normalized nonnegative axes, and equivalent metadata helpers.
C++ adapters for spans, shapes, pitches, status, checked conversion and
immutable async buffers are in [ort_common.cuh](ort_common.cuh),
[ort_buffers.cuh](ort_buffers.cuh) and [ort_entry.cuh](ort_entry.cuh).
They implement only the exercised contracts. Selections include the
following constraints.

- Float32 payloads unless specified. All buffers are separate. Old launches
  without stream arguments and device copies use the active stream. For
  #4012, the zero initialization uses stream-ordered memset, included in
  both timers of the new zero path. This scope omits possible differences
  in host-side synchronization. For ScatterElements, retain the full
  initial device copy. Only unique permutations, partial along axis zero
  or full, to avoid a later documented problem with dimension collapsing.
- Expand, Resize and ScatterElements use metadata preloaded in device scratch.
  For Resize, asymmetric coordinates, floor and integer upscaling permit an
  exact repeat reference. Retain both GPU mapping and data movement. Reserve
  scratch for both the prefix and the mapping in generic paths. This is
  conservative padding of a device allocation. Use constant padding on Pad,
  nearest interpolation on Upsample, no invalid index cases. The Where mask
  and payloads are independently generated. Other lookup distributions
  are ordered, a single index, or random within the first 16.
- Transpose extracts the caller's flattening, launch eligibility and 3D/4D
  choices. Reject cuBLAS and identity. For Split both revisions contain a
  fast equal-part kernel but the old forward caller always uses SplitImpl.
  For Slice extract FlattenOutputDims and launch the forward specialization.
  For Tile preserve the copy decisions of each source revision.
- All operators use PyTorch functional equivalents for exact equality.
  Finite payloads, poisoned outputs, guarded input and output tensors,
  immutable read buffers and metadata checks. Every change uses the same
  input across arms and separate old/old/new bindings. Check before timing,
  after graph creation and after each timer. Log the captured launch names,
  node kinds and geometry, without collecting GPU counters. Test preflight
  with no timers. Keep interrupted or superseded work separate with reasons.
- Sample the PR order and then take its anchor before shuffling the rest
  within that PR. The auxiliary rows can be interleaved with the 16 queries.
  Randomize mode and arm orders by a separate RNG. Three passes with distinct
  input seeds. Realizations do not cross PRs. Matched offset comparisons
  within one PR explicitly share a source seed.
- The primary grid uses output size for the minimum/maximum rankings.
  Width is the selected output axis for Slice, GatherElements,
  ScatterElements, Split and OneHot, the last input axis for Transpose,
  the input copy length for Tile (one row for batched copy, final width
  in generic cases), and the last output extent otherwise. Strata proxy
  shape, rank, index type, permutation, equal partition, broadcast or branch
  as recorded. None are tuned using the new measurements.

## Separate mechanism controls

- #10891, keep the new code and its four elements per thread but request its
  existing tile 16 variant on the same inputs that would take tile 32.
- #12175, call the new generic path when sizes are equal.
  #8408, call the new generic path for otherwise eligible spatial padding.
- #13641 and #11374, keep the new device code, bypass host dimension
  coalescing. The latter can change the resulting 2D/general dispatch.
- #11053, vary input work for a fixed number of output elements. Also vary
  input and output alignment together by one or two elements, preserving
  the logical values. Compare both revisions. No claim about one pointer
  in isolation.
- Compare the submitted endpoints only in primary cells. Auxiliary cases
  and arms are intervention evidence and are excluded from the primary
  selection count, test budgets and public performance gate.

## Label details

For a given timer compare medians of paired new/old times within each
process. A PR is admitted on its anchor in process zero. An alarm there
or elsewhere refers to the same-process observed slowdown of more than
20%. A regression is a held input with both later two-sided marginal
95% bootstrap interval lower endpoints above 1.20. Require 31 randomized
blocks per input, timer and process. Report separately a +2 microsecond
lower limit on both absolute differences, both-process A/A within
[1/1.05,1.05] or under 2 microseconds, and a simultaneous one-sided 95%
rank bound over 580 × 2 timers × 2 held processes, conditional on
independent blocks. Show the conjunction with repeated admission, retaining
negative findings and timing-mode reversals. Separately show interventions
paired with the submitted new path. Do not count interventions as PRs.

A changed operator family is counted once if any admitted PR of that
family has a confirmed regression. Also report the result of retaining
only the first included PR of each family, irrespective of measurements.
Remove each author label in turn. Do not use these correlated menus
to estimate a population incidence. Policies use the existing first-alarm
replay and the exact uniform expectation for count budgets. The measured
cost covers both timers, verification, and any auxiliary arm of that
configuration. It is not a CI time forecast.
