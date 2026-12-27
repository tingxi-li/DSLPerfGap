# Do two inputs with the same useful work take the same path?

## Scope and provenance

This mechanistic study is separate from the PR incidence estimates. It
follows **one implementation family**, chosen after reading documented
limitations. These are two real, dependent, opt-in CUDA edits in FBGEMM.
NVIDIA callers would have to select V2 and enable the thread-per-bag
option, which is off by default. Do not imply a default user regression
or a discovery of an undocumented hazard. The developers discuss
skew and the effect of trailing indices on selection. Our questions
concern the magnitude, placement, transfer and observable consequences
on A100. No input to these experiments changes the original admissions
or labels.

| PR | First-parent change | V2 mode |
|---|---|---|
| [#6835](https://github.com/pytorch/FBGEMM/pull/6835) | [8720c77](https://github.com/pytorch/FBGEMM/commit/8720c77e33b9e329b52a60695c3d1dcff4a1127f) | WARNING |
| [#7021](https://github.com/pytorch/FBGEMM/pull/7021) | [a743c7b](https://github.com/pytorch/FBGEMM/commit/a743c7b27cfac6e666fc852d296033716836c386) | WARNING_ALLOW_TRAILING_INDICES |

GitHub reports both PRs as closed without a GitHub merge. Use the
resolution links and the first-parent commits on the pinned default
branch, then verify that the file at each proposed head equals the
landed CUDA file. The checked-out header trees are those at the
respective revisions. The header variation at #7021 does not enter
the build. Preserve all six identities in bags_sources.csv.

Run the unedited V2 CUDA implementation at each immediate parent (old)
and landing (new) with the option enabled wherever present. Capture a
second parent graph (aa). Parent #7021 already supports #6835 but keeps
mode 7 on the warp path. Compare the landing to itself with the option
disabled (off, warp), and for isolated timings with the host branch
forced to thread (thread). Separate locally bound libraries keep cached
feature state distinct. A short binding chooses V2 with constant mode,
fixed per-table batch, no prefetch, no VBE and ordinary offset adjustment.
A missing error-string helper in pinned PyTorch 2.8 is supplied solely on
the failure path. No GPU code is rewritten. Check identical device text
between the three landing builds for each pair and retain all sections
and header hashes. Verify the chosen launch using CUDA graph metadata.
The measured operation includes clearing the warning tensor.

## Intervention menu fixed before A100 timing

Start with 21 non-VBE rows of the two H100 tables preserved in the
commits. Reconstruct those coordinates using constant lengths, i64
and seeded valid indices. Reuse the 100K and 40M row counts documented
for the corresponding sweeps or trace. These are shapes, not the
unpublished trace values or their timer. Compare the reported within-build
option ratio separately from the local option and parent changes.
No original search, test or acceptance process is inferred.

Use bags_grid.csv (438 coordinates in 126 groups) and bags_pairs.csv
(268 directed contrasts). The generator preserves overlaps. The unit of
a contrast is two input configurations in a single scheduling group.
No independence across these contrasts is assumed.

* **Length and position.** In #6835 at B = 131072 and i64 use mean
  lengths 1, 2, 4, 8, 16, 20, 32, 48, 64, 72 and 73. Repeat a subset at
  B = 32768, with i32 or under #7021. The same flat indices, address and
  per-table count are kept throughout each group. For q = 2, 8 and 32
  put qL elements at the first position of each q bags, compared with
  constant L. Verify all 78 resulting offset arrays against the exact
  utility added later by [#7042](https://github.com/pytorch/FBGEMM/pull/7042)
  at [a779aa4](https://github.com/pytorch/FBGEMM/commit/a779aa40cdc980bfece91fa9b5945bb95217bda6).
  This is credit for a benchmark operator, never a third optimization
  or a claim about the earlier tests. For the 78 matched placement pairs
  move only the empty positions. Place the same long bags in groups
  of 32 followed by 32(q−1) empty positions, keeping nonempty order and
  the same histogram inside every consecutive 1024 positions. At q = 32
  on the main grid add groups of 2, 4, 8 and 16, a shift from lane 0 to
  lane 31 and seeded random positions per 1024. Report the sum of maxima
  over logical groups of 32 as a description of the layout. It is
  neither a counter nor a measure of executed instructions.
* **One unused element.** #7021 legally ignores elements after the
  final offset. Supply an out-of-range sentinel immediately outside
  the last consumed index. The same allocation is visible either
  through a view of length BL or a view of length BL+1. No offset,
  index value, alignment or memory address changes. For every L up
  to 72 with L times the index width divisible by 64, set
  C = 2048 floor(L / ceil(L / 32)). Cross the thresholds with B equal
  to C−1, C, C+1, 2C−1, 2C and 2C+1. The host uses the physical size,
  so it expects the floor 2C for the short view and C for the long one.
  Predict warp to thread in the three interior cases per width and
  length (39 switches). The remaining 39 are controls with the same
  selected branch. Compare the paired effect of the view under enabled,
  parent, off and forced thread separately. This manipulation changes
  a scalar argument to the GPU as well. Check the two fixed paths
  before attributing timing differences to branch selection.
* **Measured distributions.** Use the complete directed edge lists for
  Stanford SNAP [Amazon 0302](https://snap.stanford.edu/data/amazon0302.html),
  [HepTh](https://snap.stanford.edu/data/cit-HepTh.html) and
  [Notre Dame](https://snap.stanford.edu/data/web-NotreDame.html).
  For each orientation, each node is one bag. Preserve edge multiplicity
  and within-list order, renumber nodes by increasing identifier and
  retain empties. Permute whole lists at random or stable sort by
  length. Check that undoing the permutation recovers all indices and
  lengths. The new order also reorders index values in memory. Use
  these as public index workloads, without claiming a production
  recommendation trace or cost-free sorting.

## Correctness and timing

Use probes and full preflight in a distinct process before timing each
change. In preflight, insert three illegal **consumed** indices in each
arm across index widths, view types and enabled dispatch choices. Require
exactly three warnings in the counter and replacement at precisely
those three positions. For all valid inputs require zero after poisoning
the counter and unchanged rows, offsets, indices, guard regions and
unused sentinel. Repeat before and after timing. Stop the affected
panel on unresolved failures and keep attempts.

At the 46 designated coordinates also append an actual sum
EmbeddingBag forward call for D = 8 and 64, using only the consumed
indices and the same FP32 weights within a group. Each weight is a
sum of two independent integer features with column-specific integer
coefficients and a column offset, scaled by 1/128. The largest possible
integer partial sum is below 2^24. Require exact elementwise agreement
after output poisoning against independent integer prefix differences.
After removing empty positions for the synthetic placement comparisons
or undoing the real-list permutation, check identical output hashes.
Inspect identical suffix launch multisets after removing the checker.
This is an inference module with synthetic weights, not FBGEMM's whole
TBE, a GNN, a service or a costed reordering proposal.

Use three fresh processes per PR with different seeds and shuffled
groups. Use CUDA event time in microseconds for one graph replay.
Recopy both inputs to fixed destinations before **each** arm. Exclude
generation, validation, transfers, capture, ordering and restoring the
logical order from intervals. For the local op, either write 256 MiB
before each start event (primary) or first replay the same invocation.
For the module use the restored inputs with neither preparation.
A distinct graph is used for each arm, scope and visible size. Varying
the contents alone reuses a graph. Pre-initialize events, warm all
calls, queue a delay and draw 31 randomized complete blocks across all
the variants and arms in a group. Save order, samples, launch nodes,
host and toolchain fingerprints and device telemetry. No profilers or
hardware counters are required.

## Estimands and interpretation

For every coordinate and timing regime take after divided by before
in each block. Use the parent and its duplicate as separate baselines,
comparing both to new and to off. Also compare new to off, and thread
to off when isolated. For each directed pair take target over source
for each path, then the interaction as the ratio of the target and
source treatment ratios **within each block**. Report paired time
differences alongside ratios and difference-in-differences alongside
interactions. Display the average of process medians over confirmation
runs 1 and 2 (and both controls where relevant). Run 0 is a separate
screen. Never subtract medians to construct a paired effect.

Use 1-based order bounds 11 and 21 of 31 within each confirmation
process. Envelope both processes and both controls where available.
Require a stable A/A median in each confirmation, at both coordinates
for a pair. For local timings use [1/1.05, 1.05] or an absolute paired
median gap below 2 microseconds. For the module require (0.99, 1.01).
Flag a local loss at lower >1.20, gain at upper <10/11 and an interior
interval when wholly in (10/11, 1.10). Also mark losses with a paired
lower gap >2 microseconds. For the module use (0.99, 1.01) with strict
inequalities in all decisions. Keep open and unstable cells visible.
Report both directions of a gain-to-loss switch only when the two
parent comparisons individually resolve. Do not turn an unresolved
case into a tie. Report the same status on the directed ratios.
For the tail contrast, count separately those with a predicted and
observed switch, a resolved time change, and both fixed controls
interior. A changed launch alone does not imply a timing effect.

Also report simultaneous sensitivity using ranks 3 and 29, with a
conservative upper bound of 150000 one-sided tails (968 single contexts
with at most 7 primitive comparisons and 600 paired contexts with at
most 11 each, twice for each of runs, directions and ratio/gap).
The order bounds rely on independent block signs conditional on each
process. They give no interval on a population of changes or future
devices. Overlay exact 2 microsecond checks, both preparations,
placebos, empirical lists, and downstream effects before interpreting
a large percentage. The two changes are never counted as independent
replications. No new test rule is optimized on these observations.

## Reproduction

The common environment, isolated measurement copy and GPU lock in
[README](README.md) apply. Run the following from that copy, with
the source, graph and compilation steps on CPU. The installed PyTorch,
NVCC, GPU target and compilation flags are fixed for both sides.

```sh
python -m experiments.merge.bags_source --fetch
python -m experiments.merge.bags_skew
python -m experiments.merge.bags_graphs --fetch
python -m experiments.merge.bags_design
python -m experiments.merge.bags_build
python -m experiments.merge.bags_suite --smoke
python -m experiments.merge.bags_suite
python -m experiments.merge.verify --stage bags --publish
python3 -I -S experiments/merge/check_bags.py
```
