# Empty segments and reduction parallelism

This follow-up is a separate implementation in the same repository as
[the index check](BAGS.md). We selected it by inspecting first-parent
changes with an independent integer reduction and a precise dispatch
rule. The operator also understands empty segments. Freeze the two
panels before either GPU trial. It is a mechanistic case, excluded from
the prevalence and testing-policy cohorts.

## Code and evidence

[FBGEMM #6998](https://github.com/pytorch/FBGEMM/pull/6998) changes
segment_sum_csr for integer values. The proposed head is closed on
GitHub. The corresponding first-parent [landing](https://github.com/pytorch/FBGEMM/commit/70ac1b621531e89c6292c48e71da81a21fbeaacc)
reproduces the proposed CUDA file, local header and test. Confirm that
the one header difference between PR head and landing is unused and
that the immediate parent and landing use the same headers. Pin all
identities, build flags, libraries and revisions.

Give each library a private registration for the original forward
function. The reporting shim and toolchain match the [bounds-check
build](bags_build.py). Compare parent (old), an independent capture of
the same operator (aa), and landing (new). The source change replaces
a block reduction on each tile of up to 256 integers with strided
per-thread accumulation and one block reduction per assigned slice.
The landing can split a segment across Y blocks, which requires zeroing
output and using atomic updates. In contrast FP32 retains the tiled
order and Y = 1. For integers with N values and S segments the CUDA
host chooses

    Y = max(1, min(ceil(floor(N/S) / 4096), floor(4096/S))).

Use two host-only interventions that force Y = 1 or Y = 2 on the
landing (one, two). Verify identical GPU text sections and check actual
launch dimensions and initialization nodes. This intervention changes
the package of parallelism, initialization and stores. It cannot
separate their individual contributions. A third, explicitly modified
kernel (skip) retains the landing's selection and bypasses all reduction
work for empty segments, directly writing zero if Y = 1. Its device code
changes and can affect nonempty segments as well. Retain the corresponding
uniform inputs. Do not present the local modification as an upstream fix
or identify resource utilization from timings.

The landing reports a change in *per-step* time for one kernel in a
collation trace from 1.06 to 0.14 ms, with only a few long segments.
Trace contents, multiplicity and an exact timed input are unavailable.
Do not reconstruct that number from synthetic inputs or apply the public
admission gate. Use the two correctness inputs from the PR, generated
in their original seeded order with the pinned PyTorch CPU generator.
The tests use signed i32 and i64, CSR pointers in i32, seven segments
including two empty, batch three and 1,276,395 total values. Distinguish
these from the 18 researcher-selected long, uniform cases (1, 7 or 32
segments, lengths from 16384 through 262144).

## Matched tests

The fixed [grid](segments_grid.csv) contains 459 cases scheduled in 85
groups. Retain the full [pair list](segments_pairs.csv), including
unchanged paths, independently of effects. For the boundary experiment
start from 4097S values, where S is in 1, 2, 7, 16, 63, 128, 512,
1024, 2047, 2048, 2049 or 4096. Within a group use the same address
and prefix, holding all earlier segment boundaries fixed.

* **One consumed value.** At 4097S−1 the floor mean is 4096. Adding one
  value to the final segment raises it to 4097. Predict Y = 1 to Y = 2
  for integers through 2048 segments. Also add one value immediately to
  the left and right of this transition as controls.
* **One empty result.** At 4097S append an empty segment to the same
  data and pointers by extending the offset tensor with a duplicate
  final offset. Predict the inverse switch. All original outputs must
  agree and the new one must be zero. Output length and the x grid
  change. The same addition starting at 4097S−1 leaves Y fixed.
* Both comparisons include controls above the grid cap and FP32
  controls with the same dimensions. Besides near-uniform lengths,
  concentrate all values in the final segment for signed inputs at
  S = 2, 7, 16, 63 and 128. This produces 30 switches and 8 no-switch
  pairs per comparison. Keep the 10 comparisons of balanced and
  concentrated lengths at exactly the same N, S and Y.
* **Reuse the offset tensors.** Carry across 21 integer grids of
  constant, skewed or rearranged segments from #6835. The upstream
  first-of-group pattern and our change of position are described in
  [BAGS.md](BAGS.md). Retain 63 integer skew contrasts and 63 matched
  placement contrasts with identical length histograms and nonempty
  order. Replicate 12 of each in FP32. The reduction uses a new array
  of small signed integers. Only the **offsets** are common between
  the two operators. Also compare the same three real directed edge
  lists, two orientations and three orders (both integer types). Use
  a deterministic small signed feature per neighbor ID. These are
  reductions over real lists, without claims about a model or a
  complete input pipeline.

## Measurements and decisions

Use upstream inputs untouched, otherwise generate bounded integer-valued
tensors with different seeds per process. All integer partial sums are
representable in their target type and the integer values used in FP32
sum to exactly representable results in any reduction order. Require
exact equality at every output against integer prefix differences,
both before and after timing. Check the recorded integer test hashes.
Check order-invariant hashes after undoing graph permutations or
removing synthetic empty segments. Guard storage and poison graph
outputs. Preserve all failed records. A separate full correctness
process (r = 3) is required before timing.

Use independent processes r = 0, 1, 2, with randomized group order and
31 complete randomized blocks within each group and timing mode. Reuse
the same storage for every intervention. Copy the full inputs before
each arm, outside its interval. Where N or S changes use views, where
only content changes reuse the same captured graph. Time one replay
including its output initialization, after a 256 MiB write (primary)
or after one immediately preceding replay. On 227 designated coordinates
also time a single direct call from a synchronized host until GPU
synchronization returns, including allocation, dispatch and submission.
These are three distinct estimands. Log names, dimensions, raw orders,
paired samples, GPU clocks, other clients and build fingerprints.

Apply the local operator margins and paired rules from
[BAGS.md](BAGS.md) to all three modes. Use both parent baselines for
the change and for the additional one and skip contrasts where available.
Also compare one to two, and new to skip. For each pair of inputs
compare target to source for each implementation (both parent baselines
as a single envelope), and the interaction of input with the parent
to landing change. Interactions are formed within a block. Report
changes in microseconds and ratios. Point estimates average the paired
medians across controls and confirmation runs 1 and 2. First-run alarms
use only the first baseline and do not confirm themselves. Retain all
inputs with unresolved outcomes. Keep separate the loss threshold
(20%), the additional 2 microsecond check, speedups (1.10×) and the
interior interval. For the intervention comparisons a loss refers to
the stated numerator, not necessarily the PR. Use order ranks 11 and
21 of 31 for the primary envelopes. For the simultaneous sensitivity
use ranks 3 and 29 with an upper bound of 180000 one-sided tails across
comparisons, two confirmation processes and both directions of both
ratio and delay. The order bounds require independent signs conditional
on the process. Report both positive and negative outcomes and avoid
treating repeated conditions as independent changes.

## Reproduction

Follow [the pinned environment procedure](README.md) and run
the source checks and build on CPU, then the two stages under the
same measurement lock. The public graph files are shared with #6835.

```sh
python -m experiments.merge.bags_source --fetch
python -m experiments.merge.bags_graphs --fetch
python -m experiments.merge.segments_source --fetch
python -m experiments.merge.segments_design
python -m experiments.merge.segments_build
python -m experiments.merge.segments_suite --smoke
python -m experiments.merge.segments_suite
python -m experiments.merge.verify --stage segments --publish
python3 -I -S experiments/merge/check_segments.py
```
