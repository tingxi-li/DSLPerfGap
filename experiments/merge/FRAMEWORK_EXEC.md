# Forward-path tests on OneFlow and Paddle

Read [the sample definition](FRAMEWORKS.md) first. Keep this extension
separate from the previous 174 changes. The primary observations are
matched historical CUDA routines on an A100. Treat results on GH200
and RTX 6000 Ada as pending.

## Sampling workloads

The [workload ledger](framework_grid.csv) and
[source notes](framework_sources.csv) describe 40 fixed attempts. The 900
rows include 40 anchors, 640 distinct held tests within the corresponding
PR and 220 other comparisons. An anchor is a simulated development
workload. Use the first supported public example, prioritizing the
specific width 1152 on #78321. A proxy can reflect a stated goal in
the absence of a directly usable example. Keep the 16 tests disjoint
from the listed public examples of that change, including examples
beyond the anchor. Include unsuccessful attempts and all exceptions.
Repeated shapes across PRs are intentional.

There are 180 listed operator configurations in 18 PRs. Count labels once
per PR, even if many configurations are supplied. Group paired timings
with dimensions and precision (11 PRs, 90 rows) separately from dimensions
with assumed precision (4, 46), configuration-specific evidence (2, 35)
and an implementation comparison (1, 9). Earlier inspection included
the authors' numbers and other studies on this device. The subset is
deliberate and includes successful and unsuccessful public examples.
See [the image ledger](framework_images.csv) for the hashes of the
benchmark figures inspected in addition to PR text. Actual input values,
builds and hardware can differ even on paired rows. All inputs are synthetic.

Use m by n matrices on the device, optionally with an inner dimension.
The leading batch and token dimensions can be flattened. For an arbitrary
softmax axis, m and inner multiply the dimensions before and after that
axis. GroupNorm has m batches, n channels, k spatial columns and inner
spatial positions. Layout is NCHW or NHWC. PReLU uses one shared, one
per-channel (first or last), or one per non-batch element weight.
Gather and segment data have logical axes m, n, inner and index the second
axis. On #72225, mode 1 explicitly selects axis zero on the squeezed matrix.
GatherND looks up pairs of indices. Independent uniform, first-16, one-key
and cycling index lists control duplicate frequency and locality.
TopK selects the k largest of n values in each of m rows. #30403 transposes
both data and outputs within the measured operation. #10009 returns only
indices. Use rank-one inputs on #40941's single-row sorted path, keeping
selection-only controls separate. Reuse seeds on matching dimensions
within a PR. Use independent seeds across processes.

On #50362 run without the optional fast math flag for the primary decision.
Repeat with the flag in a diagnostic panel. Keep #43118's disabled fast
path disabled. #78321 uses the default accuracy flag, including its direct
non-power-of-two path. The #65711 path is residual addition with bias,
affine normalization, quantization and an int8 output. #43226 uses residual
addition and affine normalization in inference mode at zero dropout.
Inaccessible branches and unneeded type registrations can be omitted.
The sample excludes backward paths and compiler version comparisons.

## Validity and timing

Check builds with Git blob content hashes and a separate hash of each
generated translation unit. Pin source and launch logic in
[OneFlow](framework_flow.py), [Paddle](framework_paddle.py) and
[normalizations](framework_pd_norm.py). Framework tensor, stream,
allocator and operator registration plumbing is replaced with standalone
bindings. Temporary storage is preallocated. Preserve device copies,
reductions and output writes in the selected path. Use CUDA half and
bfloat16 types for compatible native arithmetic. CUB, cuDNN and toolkit
versions are those of this fixed environment. Assume valid shapes,
finite values and contiguous aligned input. No end-to-end claims about
the cost of running either upstream framework follow from these bindings.

Use one separate untimed commissioning seed, then three process repetitions
per group. Check every case against an independent implementation before
timing, after graph capture, and following each timer. Recompute numerical
comparisons, verify input immutability and check allocation guards. Use
exact comparison for movement, PReLU, segment, TopK and residual data.
Generate unique per-row TopK keys and use the generating permutation as
oracle. For ordinary outputs compare with FP64 computations rounded to
the target type. Use elementwise absolute plus relative error, respectively
5e-5 and 5e-5 for FP32, .002 and .003 for FP16, .012 and .015 for BF16.
Check FP32 statistics at .0002 and .0002. For #65711 use the distance to
the unrounded clipped quantizer, at most .501 of a code, and record exact
code mismatches. The main question concerns inference outputs. For Paddle
fast LayerNorm V2 separately recognize the historical inverse standard
deviation in the auxiliary buffer. Require numerical agreement with
one of the two conventions, retain both checks, and also report decisions
requiring the ordinary variance convention. Preserve all invalid cases.
A comparison needs complete validity on all 17 core inputs in all three
processes for admission. A failure in a supplementary panel affects its
own denominator. Do not substitute a different anchor.

Record old, a second old binding with separate outputs (A/A) and new.
Use 31 randomized paired event blocks after warmups, one call per interval
and 256 MiB scratch writes before each. Record both direct launches and
CUDA graph replays in randomized order. Primary decisions use graph replay.
Direct events are a separate sensitivity to submission costs. Record actual
CUDA graph node names, launch configuration, environment and telemetry.
Clock information is sampled. No hardware counters are required.

## Decisions

Use median paired new/old on the anchor in process 0 at most 1/1.10.
On a held input a screen needs a process-0 median above 1.20. Confirmation
needs the lower 95% median bootstrap endpoint above 1.20 on that same
input in each of processes 1 and 2. Also count material gains (both upper
endpoints below 1/1.10), confirmation without screening and cases where
the anchor passes on all three processes. Sensitivities include a paired
increment over 2 microseconds, both old denominators, median A/A drift
within a factor of 1.05 or under 2 microseconds, a simultaneous order
bound and exclusion of the reverted #76890. Show each project, operator
and the subset with public paired evidence. Require every listed example
in a public panel valid for its all-examples decision. Show the geometric
mean and whether *each* example clears the gate. Do not impute the frequency
of these workloads in deployment.

Reapply [the earlier ranking code](design.py) at identical input budgets.
Use output element count (one count per TopK pair), the operation-specific
width, and a pre-measurement path proxy, all stored in the workload ledger.
Compare minimum, maximum, alternating extremes, boundary and path to uniform
sampling without replacement. Report joint discovery on the same screened
and confirmed input, first-alert checks and misses, including false alerts.
As an additional, more expensive diagnostic replace the static path proxy
with the pair of observed graph signatures. Use node kind, kernel name,
block dimensions and dynamic shared bytes, excluding grid size. Require
capture on the whole core list and charge that separately. This policy
uses no times to rank. Compare recorded costs as within-process estimates.
Avoid a claim of superiority based on a few favorable comparisons.

## Reproduction

Provide pinned OneFlow and Paddle histories per [the frame](FRAMEWORKS.md)
and these checkouts below MERGE_DATA. Use Eigen at
f612df273689a19d25b45ca4f8269463207c4fee in eigen and CUTLASS at
ad7b2f5e84fcfa124cb02b91d5bd26d238c0459e in cutlass. Both must have clean
working trees. Use a separate workspace or results tree for a new run.

~~~bash
python -m experiments.merge.framework_design
python -m experiments.merge.framework_build --publish
python -m experiments.merge.framework --group flow --run 0 --smoke --out /tmp/fw_check
python -m experiments.merge.framework --group flow --run 0
~~~

Run on an exclusive device under the project clock wrapper. Repeat for
groups flow, soft, norm, index, top and runs 0, 1, 2. Smoke always chooses
seed index 3 and takes no timed samples. A local hash records versions
and serves as an audit aid. It does not establish a public registration.
