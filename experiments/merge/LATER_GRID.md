# Can one parameter separate the gains and losses on the later PRs?

A targeted replication of [CROSS](CROSS.md) on **all** I–M admissions
with a confirmed held loss. We know the main results, one-coordinate
analysis, many separate diagnostics and some model traces. Five of these
ten changes have an opposite pair differing in a single scalar among
the original 16 held rows. This protocol precedes timing the new grids.
Keep the units distinct. There are ten changes and 22 original loss inputs.
Adding configurations does not add independent PRs. No changes to the
selection, admission, testing policies, estimates or sample size in RQ1.

## Pairing before measurement

Use the ordinary gain and loss flags of [the 17-input study](REVIEW_COORDINATES.md).
Exclude the development input even if it would be closer. For each
confirmed loss choose the held confirmed gain minimizing these quantities
in lexicographic order.

1. Number of structural changes to the list arguments (a whole list of
   different length counts once). Prefer inputs of the same rank.
2. Number of differences in the scalar leaves plus those structural
   changes, before coupling any dimensions.
3. Original ordinal of the gain.

Keep both endpoints and cross the two levels of each differing parameter.
Zero bits identify the original loss, all ones the gain. Reuse each unique
argument map once per PR within an experimental process. Retain the whole
family if any endpoint fails to reproduce. Keep input rank change together
for OneHot. GatherElements uses the primary binding with equal non-axis
sizes. Couple the non-axis width of data and indices and require the
gather count not to exceed the data dimension along the selected axis.
These two types of compound factor do **not** qualify as a change in one
scalar parameter. Record them explicitly. Cap a new Tile output at
2^26 elements before allocation, including combinations that would exceed
the historical signed input limit. No clipping or replacement. Check all
other binding-specific invariants during plan construction.

The frozen primary record is [later_grid_inputs.csv](later_grid_inputs.csv),
derived from the earlier review inputs, and compared to them on rebuild.
The full plan includes omitted corners and coincident points in overlapping
designs. Save the correspondence with every original 17-row input even
when one of the extra combinations happens to coincide with the development
row. Distinguish a new held input from an already tested input elsewhere
in the project. Additional diagnostics outside the 17-input menu are
irrelevant to the latter menu comparison.

## Remeasurement

* Retain the historical binaries and wrappers of [I](GGML.md),
  [J](ORT_EXEC.md), [K](ATEN_EXEC.md), [L](LANES_EXEC.md), [M](LM_EXEC.md).
  Only Top-K #28713 is eligible in I. Keep its set equality, distinct
  random scores, direct timing and original graph exclusions. Retain
  graph timing as the primary measure for J–M. Also save the alternative
  timer whenever it is defined. Do not combine alternatives into
  the primary labels. Use no new source changes or comparator selection.
* Run every planned valid corner in a separate preflight, followed by
  three new processes per PR with fresh seeds, changing the order of
  inputs by process. Use the same data generator seed across a PR's
  settings within a run, including the two layouts of a shape when
  present. Different extents, encodings or value distributions may
  change the tensor even at a common seed. For the two ATen matrices
  on the softmax path, separate PRs remain separate comparisons.
  Set preflight aside. The I worker's built-in timings in preflight are
  discarded. Keep its ordered and unordered equality checks separate.
  Use 31 matched blocks, original warmup and reset logic, eviction before
  each timed call, and a third arm repeating the parent. Record checks
  before and after timing and kernel geometry for captured calls. Require
  all mandatory numerical checks and the expected duplicate at the input.
* Log every failed or excluded comparison. Never change an original
  label when a separate repetition differs. The machine, toolchain
  and clocks are those of the other A100 comparisons. No counters.

## Tests and reporting

Compare the matched new / parent ratios through the same median interval
as RQ1. Require the classification in **all three** new processes. A
lower endpoint above 1.20 gives a loss, upper below 1/1.10 gives a gain.
An upper bound at or below 1.20 rules out a large loss on that input
at the stated confidence level. Leave other conclusions unresolved.
Repeat with both old denominators and simultaneous two-sided sign bounds
using every scheduled valid cell, both timers (even when a timer is
unavailable), both denominators, all three processes and both tails.
For each process and denominator the 1-based lower rank is the largest
j with the cumulative binomial(31, .5) probability at j−1 no larger than
.05 divided by this family size. Use the symmetric upper rank. Union
bounds require no independence across corners or processes, but assume
independent blocks within a process. Also show the separate direct and
graph results with their own exclusions.

1. Did the loss reproduce, did its gain reproduce, and did both? Report
   the 22 fixed pairs and the ten PRs, including failures.
2. At the *original loss*, change one scalar to the corresponding value
   of the paired gain. Count original losses and PRs for which this leads
   to a verified gain. Separately ask if it suffices to rule out a 20%
   loss. Require the original loss to replicate in either case. Report
   which of these diagnoses were already available in the original held
   grid and which require a new corner.
3. Anywhere inside each chosen design, count scalar edges with a certified
   reversal. Report changed argument, which end is slow and the initial
   timing on each side of the PR. Show a version requiring both selected
   endpoints to replicate. Deduplicate each unordered pair of actual cells
   within a PR. Compare to the original scalar edges on all 16 held
   inputs. This asks how much evidence a diagnosis can uncover *after*
   observing a failure. It says nothing about discovery on another PR.
4. For the complete scalar 2 × 2 faces, use [the same
   interaction](CROSS_EFFECTS.md), relative cost at opposite corners
   multiplied and divided by the product at the two remaining corners.
   Test departures from [1/1.20, 1.20] consistently across all three
   processes and both old denominators using simultaneous bounds.
   Report deduplicated faces and PRs with at least one such interaction.
   Retain the orientation and the four indices. As a stronger case check
   whether the change along one axis is above 1.20 on one side and below
   its reciprocal on the other, under the same bounds. A crossing of
   absolute gain and loss thresholds and a change in this relative effect
   answer different questions.

These are setting-level interventions. They need not isolate a particular
instruction, establish a hardware bottleneck or imply that a developer
can freely change an application's inputs. Timing changes, dispatch paths,
validity and old-copy sensitivity remain distinct. Report discoveries
from the original grids and the follow-up separately.
