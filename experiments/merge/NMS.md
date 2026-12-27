# One detection primitive through five landed changes

A prospective extension on A100 while the remaining inference measurements
are running. The 174 distinct PRs in the primary ledger, their protocols,
and all thresholds stay fixed. No timing of any of these five changes by
this study precedes this design. The published benchmark numbers, PR
discussions, source, synthetic design, compiler compatibility fixes, COCO
sample and CPU model construction have been examined. The case was
selected for its explicit history of performance testing and for its
dependence on dynamic cardinality, not as a sample of all object detection.
There is one lineage. Do not add five independent successes or failures
to the headline count. Distinguish native changes and changes in dispatch.

## Source audit

Use the first-parent history of Torchvision at
[4174d08](https://github.com/pytorch/vision/commit/4174d08e42fb04453a373a1208bb086913347adf)
and check the Python boxes module and both historical NMS CUDA paths.
Take the five landed changes to the CUDA performance of NMS or the
eager batched NMS dispatch, from 2020 through the last threshold update.
Other fixes, type changes, test changes and ports do not enter this panel.
See [exact commits](nms_revisions.csv) and [numeric comparisons](nms_public.csv).
Use the merge's first parent even if the API base differs (#1704).

* [#1704](https://github.com/pytorch/vision/pull/1704) skips the lower
  triangle of work blocks and replaces a division in the overlap test.
  The reported gain used 20 Mask R-CNN inputs not included in the PR.
  Use generated boxes here. Demand exact output on each accepted test.
  Separately measure both single-hunk versions. Keep the actual kernels,
  not a simulation of their work.
* [#3426](https://github.com/pytorch/vision/pull/3426) adds per-class
  execution at large N. [#4990](https://github.com/pytorch/vision/pull/4990)
  moves the CUDA threshold after [a discussion of time, memory and class
  count](https://github.com/pytorch/vision/issues/1311#issuecomment-781329339).
  Do not infer that either claimed a general speedup.
* [#8766](https://github.com/pytorch/vision/pull/8766) replaces a mask
  transfer and CPU scan with a GPU scan. The [maintainer's measurements](https://github.com/pytorch/vision/pull/8766#pullrequestreview-2630596921)
  vary the number of boxes but generate strongly overlapping inputs.
  This is a public before/after reviewer comparison, not a reported author
  table, and belongs to ordinary NMS.
* [#8925](https://github.com/pytorch/vision/pull/8925) changes batched
  dispatch after #8766. It reports both alternatives, not a measurement
  of old versus new dispatch. The PR contains two numeric panels. Replay
  10 and 80 classes separately. The code example defaults to 10. All
  three thresholds are applied to the tensor element count. With four
  coordinates per box these are **1,000, 5,000 and 25,000 boxes**.
  Above the cutoff the function iterates over nonempty labels. At or below
  it, one NMS runs on boxes offset by class. Use eager execution throughout.

Extract five distinct native versions and compile on one fixed PyTorch
stack. Replace dispatcher names, give legacy entry points internal linkage
and adapt the deprecated dispatch type expression and float binding.
Do not modify the kernels for either historical endpoint. The #1704
controls each undo one hunk. Use exact Python functions read from pinned
Git blobs. Remove tracing decorators for eager use, bind the CUDA entry to
its own namespace and retain the historical usage logger when the older
interface requires a string. Do not change any computational branches.
The two 2025 revisions have identical Python call sites except the
threshold. Both source endpoints of #8925 have identical NMS CUDA and
helper blobs. Compile independent prefix and suffix adapters for controls
and verify the shared part of the mask source.

## Inputs and endpoints

* **Public replay.** Keep all five reported NMS sizes and all eight
  sizes at both class counts. Use the public generator on CPU, FP32,
  two coordinates uniform on [0,1) and two uniform on [10,11), uniform
  random scores, random labels and IoU threshold 0.7. The original seeds
  are unavailable. Compare the two published arms on the same tensors.
  In #8925 the example regenerates boxes inside its loop over arms. Share
  the realization here to keep the workload fixed within the comparison.
  Use one warmup then 30 trials with synchronization after each
  call. In a separate randomized paired measurement include the actual
  dispatchers, not just the alternatives. Report all sizes, even when
  the branch does not change. The review measurements use synchronized
  wall time. GPU timestamps alone cannot measure the CPU scan.
* **Ordinary NMS.** At 16 fixed sizes (including neighboring 64-wide
  masks, small and large counts) use identical boxes, at most 16 disjoint
  groups of duplicates, and entirely disjoint boxes. Compare the two
  native PRs on shared inputs, relative to their own parents. Separately
  time the #1704 mask launches on already-sorted boxes with preallocated
  output. Compare upper-triangle bits, including diagonal words, and use
  sentinel values below the diagonal to check the skipped stores. Time
  the two #8766 suffixes on a common mask and order with no new overlap
  computation. Check both return the analytic answer.
* **Batched NMS.** Freeze N at the two neighbors and exact center of each
  historical cutoff, plus 8,192, 16,384 and 20,000. Cross identical or
  disjoint boxes with 1, 2, 4, 10 and 80 near-balanced labels, and skewed
  10 and 80 label cases in which nine of each ten indices have label 0.
  Keep the same boxes and scores for label contrasts. Each smaller test
  uses a literal prefix for the 1-box contrast. Scores are a fixed
  permutation of distinct integers scaled by 1/32768. Vary the permutation
  between three processes. Different classes with identical boxes cannot
  suppress one another. Class occupancy is recorded, including the sum of
  squared per-class counts relative to the square of total count.
* For each of these 168 inputs directly invoke both historical endpoints
  of #3426, #4990, #8766 and #8925. Additionally cross two class algorithms
  with the two #8766 native versions on identical input tensors. The
  forced alternatives bypass the outer branch selection. Record actual
  path, native call counts and sizes separately before timing. For the
  common Python code also run the later 25k threshold with the earlier
  native implementation. A contrast between these four experiments can
  show when the outcome of the threshold change depends on the kernel.
* On generated controls the expected retained indices are computed from
  exact equality groups and descending scores without invoking either NMS.
  On the public panel use an independent greedy CPU implementation with
  class separation and stable score order. Also run the installed
  Torchvision reference. Check exact kept index order, sets and ties, and
  mark input or comparison failures separately. Comparisons must agree
  exactly with the common oracle and reference. Never discard an unfavorable
  size from the grid. Report public and controlled eligibility separately.

## Measurement and inference

Use the locked GPU, same software and environment record as the rest of
the A100 study. Preflight separately. Use three independently seeded new
processes per panel and randomize input and arm order. Check before and
after timing. For the main replay use 31 blocks after three warmups. Time
one eager call with a synchronized start and end using the monotonic wall
clock, returning the actual tensor. Mask-only tests instead use CUDA events
around 16 repeated launches and report per-launch time. These small
device-only comparisons do not replace whole-call timing. Keep reference
calculations, instrumentation and capture out of the timed interval.
Measure peak live allocation separately above the resident operation inputs.

Use the existing 1.10 speedup and 1.20 slowdown rules with process 0 for
screening and paired median intervals in both other processes for
confirmation. Also show the +2 microsecond lower-bound criterion and a
conservative order bound across all planned comparisons per panel, both
confirmations and both directions and denominators. Run interleaved duplicate parents and
require their median ratios in each confirmation to be within a factor of
1.05 or absolute difference below 2 microseconds for a stable comparison.
Use relative PR labels only within this diagnostic. Report inactive
branches explicitly. Never use a comparison of the two forced paths to
count an improvement on an input where the PR does not switch paths.

Predefined controlled contrasts use (a) the same N and labels, varying
geometry, (b) the same N and geometry, varying label count or skew, and
(c) fixed geometry and labels on either side of each exact cutoff,
including the equality case. Test the historical endpoint and the
corresponding alternative branch on the same inputs. For #8766 contrast
identical with disjoint geometry at fixed N via the common-mask suffix.
For #1704 measure triangle-only and multiplication-only against the same
parent. Distinguish the direction of a full-call comparison from that of
the isolated kernel. The separate deployment protocol uses actual detector
inputs and complete inference. Neither these tests nor their response
times characterize live services or the original hardware.

Code and analysis details. Set the synthetic threshold to 0.7 as well.
Reserve a fourth seed for preflight. In the public loop preserve PyTorch's
lower-of-two median at 30 and the sample standard deviation in milliseconds.
Use paired blocks for all labels. Require a process-0 paired median
cost ratio above 1.20 (or at most 1/1.10 for gains), then 95% paired
bootstrap median bounds beyond that threshold separately in each of
processes 1 and 2, against both parent copies. Use 10,000 draws with
the common seed in stats.py. For the positive-cost sensitivity require
lower paired difference bounds above 2 microseconds as well. Require
numerical eligibility in all three processes. The conservative relative
order sensitivity uses the existing one-sided lower_rank with alpha .05
and factor eight times number of planned comparison-input pairs in that
panel (including all controls). Assumes independent blocks conditional on
process, as does the bootstrap calculation. It does not correct timing
drift. Report duplicate instability separately. Keep a no-switch result as
a negative control for dispatch, even when timing changes. A changed Python
wrapper can also have overhead.

For each historical threshold, compare exact cutoff with cutoff plus one
holding label generation and scores fixed on the common prefix. Compare
the PR ratios and the absolute before/after times of each side to avoid
ascribing a discontinuity in the old implementation to the new one. Show
any sign reversals by matching pairs of eligible confirmed gains and harms,
not threshold crossings of inconclusive estimates. Descriptions of selected
examples are conditional on this grid.
