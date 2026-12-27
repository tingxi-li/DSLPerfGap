# Real-use transfer of a Gather change to classifiers

[Paddle #72225](https://github.com/PaddlePaddle/Paddle/pull/72225)
sped up the published large examples in geometric mean and regressed
on narrow slices in our held set. Here we test inference of classifiers
with released weights. We know the INT32 core measurements. We have not
measured the model effects of this replacement. This exercise concerns
the historical kernel and the consuming model. It cannot establish an
upstream regression in timm or the full Paddle application.

## Fixed inventory

Choose the existing six [flat classifiers](FLAT.md) and all 21
[family classifiers](FAMILY.md). Run a zero-image CPU inference at
batch one with the frozen weights and an ATen dispatch observer. Archive
the complete [operator inventory](vision_ops.csv), including models
without this operation and other inspected operators. Use every contiguous
one-axis index invocation with a contiguous result and nonnegative in-range
int64 indices. No classifier timing determined inclusion. There are
264 such calls in 16 classifiers. These are relative position bias
lookups. Previous studies selected these panels for other questions,
including parameter storage. This is not a representative draw.

Validate actual GPU use at both precisions. Record calls on first entry
and a subsequent forward. TinyViT caches the gathered biases. Where the
operation disappears, include the first fill only in a separate
diagnostic. Reset just those dictionaries before a fill, outside timing.
No direct effect on steady-state computation is assigned to a missing
invocation. Verify the remaining calls with no change to indices,
features, layer parameters or activation functions. Flatten a multidimensional
index as a view and restore its shape in the output. The axis-zero route is
GPUGather in the parent. Both historical framework paths here register
int64 indices. Instantiate that existing template on both versions. For
the grid-only arm, keep the grid edit in [the control](GEOMETRY.md).

Use all selected models with the listed test transforms and corpus.
Eligibility requires matching the same call sequence on the actual GPU.
Report discrepancies, numerical failures and unobserved invocations.
Use FP32 and FP16. Use batches 1 and 16 on the full forward. Sample
nine groups of 16 images without replacement in each of three separate
processes, disjoint between processes. The first image is shared with
the batch of one. Reuse image IDs across classifiers. Earlier studies can
share images. Record model artifacts, indices and hashes. Use separate
untimed commissioning IDs. Full-model timing uses a complete CUDA graph,
one image batch resident on device, ending in all classifier logits.

## Input selection before model timing

Measure the actual gathered tables and indices for each measured position
on the GPU. Require identical table and index hashes across images of a
given model and precision, checked on every direct full-model reference.
Do not infer independent information from repeated copies. For each site
time 31 randomized matched blocks of old, duplicate old, new and grid.
Time both a cold single graph after a 256 MiB fill and a repeated graph of
eight calls after a preceding replay of that graph. Require exact output
equality and correct grid and kernel names. Keep inputs identical between
arms. Use the graph signatures and both old denominators.

Group within each model by dimensions, axis and index count. For shape
selection, one test uses the first occurrence of a shape. Give the same
weight to each model in the budget comparison. Compare first, most
frequent, smallest and largest output, alternating extremes, narrowest
slice first, plus uniform sampling without replacement. Test one and two
shapes. Use the first isolated process, cold schedule, new over parent
median above 1.20 as an alarm. Compute uniform chances exactly. Evaluate
against later confirmations in isolation and, separately, against the
measured full-model decision. A correct warning about a local regression
can be unnecessary for a full-model gate. This is one PR and models
share architecture families, sites and images. No general policy ranking
or formal test of independent proportions follows.

## Interventions

Freeze the choices before collecting model outcomes. No user routing code
is executed in the timed graph. All arms use the original computation apart
from the Gather substitution.

* Native leaves the model intact. Old and AA install the parent everywhere.
  New installs the merge everywhere. Measure the first position alone and
  the rest alone on a parent baseline.
* Grid applies the grid-only intervention to every merged call. Narrow
  uses the parent for widths up to eight, otherwise the merge. This static
  diagnostic derives from the earlier INT32 examples.
* Screen uses the parent in shapes that alarmed in the isolated test,
  otherwise the merge. Frequent uses the same rule on just the two most
  frequently called shapes, defaulting to the merge elsewhere. Break ties
  by first occurrence. Positive uses the merge only for shapes that
  achieved at least 1.10 speedup in the first test. Use the first position
  of the group even if later positions would lead to another decision.
  Record assignments separately for each precision. All these decisions
  use isolated process zero before any model timing, no confirmation data.

Prepare direct forward references with the released weights, verify exact
output and prediction agreement on every image and per site, then check
all captured outputs before and after timing with the same image batch.
Verify node counts, substituted grid dimensions, kernel identities and
the non-target node multiset. Keep the native model as a context, not
the denominator for historical speed changes. Use 21 interleaved paired
blocks. Require a material direction in both confirmation processes using
the old and duplicate old separately. For each process use paired medians
per image group then a two-sided 95 percent order interval across the
nine groups (ranks 2 and 8). Require A/A medians strictly inside one
percent. Use one percent as the primary margin and repeat with two and
five. A bounded result needs all four intervals inside the margin.
Report unconfirmed, unstable and invalid results. Point estimates use the
mean of the two confirmation medians. Treat groups as sampling units,
conditional on device and process. No repeated inference across correlated
images is a new PR.

For prediction, use sums of isolated process-zero paired time increments
once per actual position. Compare first-site extrapolation and sums by
call site using both isolated measurement conventions. Normalize by the
corresponding held parent duration. Compare signed and absolute errors.
No deployment inference is based solely on agreement of predicted signs.
