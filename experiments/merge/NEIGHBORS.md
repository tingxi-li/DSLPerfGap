# How close is a counterexample to an author's own benchmark?

Additional A100 experiment after [the panel study](AUGMENT.md).
We know the prior timings on both panels and the earlier 16 supplemental
inputs. The perturbations are specified before measuring this new sweep.
This is a within-change replication and extension on new inputs. It
cannot validate generalization to unseen PRs. It adds no independent PRs.
Use the previously recorded numerical mapping and precision assumptions
of [I–M](REVIEW_EVIDENCE.md) and [the two frameworks](FW_EVIDENCE.md).
No upstream author has been contacted.

## Frame and input domain

The frozen [origins](neighbors_origins.csv) are 171 distinct normalized
input tuples on all 9 and 8 changes that passed the published and locally
replayed gates in the two panels. The earlier local decision was a
geometric mean speedup of at least 1.10 without a new/old ratio above
1.20. Keep each panel separate. Not every row by itself promises a fast
result. Preserve the matched indices, dtype, direction, layout, rank
conventions and semantics. The first panel uses the direct invocation of
llama.cpp and graph replay of ONNX Runtime and PyTorch. The second panel
has eight Paddle changes, all with primary graph replay. See the
[grid](neighbors_grid.csv) and [edit ledger](neighbors_edits.csv).

Vary one integer argument at a time. Shape changes can change contiguous
strides, weight dimensions, reference outputs, input values, launch
geometry and branch choices. An integer step is not necessarily adding
one element to the tensor. Deduplicate identical destinations within
a PR before running them. Keep all origin-to-destination links. Keep
attempts below the domain and those targeting a second original example
in the edit ledger. Only targets outside the current public list are
supplemental. Identify exact input descriptor reuse against each original
frame's primary and auxiliary grids, including the earlier 16 held inputs.
The term new in that column refers only to absence in those grids. It
cannot rule out overlap with separate mechanism or deployment studies.

1. For every exposed coordinate v, try v−1 and v+1. These are the only
   unit edits. A half step uses the floor of v/2, clamped to the lower
   bound. A small case takes that lower bound. The three binary-boundary
   edits use b−1, b and b+1, where b is the largest power of two at or
   below v. Keep all legal coincident proposals in the ledger. No extra
   input is charged for evaluating a destination already tested.
2. llama.cpp ArgMax uses the two live dimensions m and n. Transpose and
   Tile expose every input dimension in order. Tile also exposes each
   repeat count. Require a genuine replication and exclude pure identity.
   Transpose dimensions stay at least two to retain the CUDA path in
   the historical binding rather than a copy or cuBLAS fallback.
3. ATen GroupNorm exposes batch, channels and spatial extent. Channels
   must be divisible by the fixed group count. A change of eight raw
   channels does not count as a unit change. Softmax uses row count
   and width. Cumsum, Triu and depthwise convolution expose every
   input dimension. Cumsum uses a nontrivial two-dimensional scan with
   at least two rows and two columns. Triu keeps the diagonal fixed.
   Depthwise convolution keeps the filter and unit stride fixed,
   generating one filter per channel and requiring a positive output.
4. For Paddle use the logical dimensions of the original extracted path.
   LogSoftmax, Softmax and PReLU expose m, n and inner extent. RMSNorm
   uses flattened rows and feature width. Gather exposes lookup extent,
   inner width and index count. Its leading dimension can also change
   when present. Keep the axis-zero matrix path at one leading row.
   TopK exposes width and k, plus matrix rows except for the historical
   rank-one vector of #40941. Hold the other parameters fixed, require
   k less than n, and retain the stricter 1 < k < n/4 on #78409.
   For #40941 and #45312 also require 4k < 3n for n at least 128
   as in both historical bindings. See the [untimed preflight
   correction](NEIGHBORS_PREFLIGHT.md).
   Use n at least two for the reductions, softmax and lookup inputs
   as specified in [the generator](neighbors_design.py). Other sizes
   are positive. The language of this study is the normalized kernel
   descriptor. Changing one flattened axis need not be a valid edit
   of a model, a whole user program or a product setting.
5. Keep the 32-bit element-count constraints of the prior comparisons.
   Record any failed attempt, including numerical checks. Do not replace
   a failed trial with a smaller or better-timed variant.

## Measurement

Use the unchanged historical binaries, input distributions, preparation
procedures and checking code of [I](GGML.md), [J](ORT_EXEC.md),
[K](ATEN_EXEC.md), [L](LANES_EXEC.md) and [Paddle](FRAMEWORK_EXEC.md).
Verify the binary identities on load. Each measurement process tests
one change in its own shuffled order. Check all inputs first with a
separate seed in untimed preflight. If a binding or reader error requires
correction, retain the record and describe the amendment. Never time a
failed preflight by hiding its status. Three fresh process seeds per PR,
an equal seed within each PR and process for matched draws, 31 randomized
interleaved blocks at every input with a 256 MiB write before each arm.
An equal seed guarantees neither equal tensors of different shapes nor
the same random observations at all unmodified coordinates. Retain both
the parent and an independently invoked parent, the historical merge and
the original control arm where applicable. Run direct and graph schedules.
Use the primary mode named above. Record the other mode for sensitivity.
Include the preparation and validation plus both timed schedules in the
measured cost to perform the original full input check. No compiler
versions or gradients are varied, and no performance counters are used.

## Questions and denominators

* Keep all 17 public-panel admissions fixed. Revalidate at the original
  gate using process zero on the fresh draws. Also record which panels
  pass against both references in all three fresh processes. Never
  retroactively change the earlier admission. Require all public rows
  checked and stable in the studied mode to interpret a reproduced panel.
  Ineligible destinations cannot serve as counterexamples. Report incomplete
  grids and reference instability. Never present a miss as absence of
  regression beyond the tested list.
* Test the individual fresh public inputs and all derived inputs. Require
  all numerical checks to pass in all three processes. On each confirmation
  require the reference ratio in [1/1.05,1.05] or the absolute paired
  median difference below 2 µs. A loss needs the lower 95% paired percentile
  interval endpoint above 1.20 in each confirmation against both references.
  A gain needs upper endpoints below 1/1.10. As secondary checks require
  the same input to cost over 2 µs extra or all relative endpoints to
  survive simultaneous sign limits. Use two possible modes, two comparisons
  to the parent, two processes, ratio and difference, two tails and all
  2,455 scheduled inputs, including failures. Use the largest centered
  sign rank compatible with family error .05. The independence of timing
  blocks and common within-process median are assumptions. No probability
  statement is made about unmeasured sizes, author behavior or publication
  bias.
* Primary proximity metric is the number of distinct previously admitted
  changes with a **direct reversal**, where a particular public input
  showed at least 1.10 in print and is a fresh confirmed gain and a unit
  neighbor of that same row is a fresh confirmed loss. Also count origins,
  unique destinations and all links. Require the *same* origin and
  destination at stricter margins. Distinguish a retained public panel
  with any supplemental loss from a paired reversal. Separately report
  half, minimum and binary-boundary edits. Effects on k, repeats and
  number of indices are not shape-only evidence. Compare a shape-only
  subset and a subset absent from the original grids. Cross-shape results
  are descriptive. All paired estimates are within the same descriptor.
* Evaluate practical review budgets separately under
  [the decision protocol](NEIGHBORS_BUDGET.md). No new inputs are chosen
  based on the measurements. Report both favorable and negative evidence.

## Execution

Regenerate the frame with python -m experiments.merge.neighbors_design
after recreating the original review and framework tables. To run the
already frozen input list, use experiments.merge.neighbors with --pr
and --run for repetitions 0, 1 and 2. For preflight use --smoke --out
pointing to a separate directory. Use the same device, clock and build
preparation as the original frames. The offline verify stage can instead
read all raw measurements without any model or GPU.
