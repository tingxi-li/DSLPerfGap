# When GPU Kernel Optimizations Regress

An empirical study of workload sensitivity and model-level impact. These are
A100 forward-inference experiments. Each primary observation is a **change**.
A PR can have many workloads, two source extractions, multiple devices or many
deployment sites. Those repetitions do not give more independent PRs.

## A100 closeout on 27 December 2026

Read the [15-page report](../../work/a100-findings.pdf) or its [edition with
table links](../../analysis/merge_rq_zh.md). The [reproduction guide](RQ_EVIDENCE.md)
distinguishes the completed study from [experiments still paused](a100_close.csv).
Use **python -m experiments.merge.verify --a100 --jobs 4** to re-create
the [completed stages](a100_stages.txt) and check the full set of outputs.
The unrestricted verification plan also includes unmeasured proposals.

The [offline input explorer](../../work/rq-workloads.html) covers the
125 admitted PRs and all 1,533 held-out workloads. The separate
[17-PR interactive page](../../work/merge-review.html) uses 552 measured
settings for eight PRs. The other nine have no model results in this follow-up.

## Start here

- [Chinese research synthesis](../../work/merge-digest.pdf) and [the table-linked edition](../../analysis/merge_digest_zh.md) connect the three research questions through [Paddle #40941](https://github.com/PaddlePaddle/Paddle/pull/40941). Rebuild with [digest.py](../../analysis/merge/digest.py) after the analysis tables and report dependencies are available.

- [Four-page English research note](../../work/merge-findings.pdf) and [the same findings with table links](../../analysis/merge_findings_en.md) cover RQ1–3 and the testing budgets.
- [Specialization and tile controls](../../work/groupnorm-controls.pdf) and [deployment at equal replacement counts](../../work/groupnorm-sites.pdf). Both figures use [matched contrasts](FACTOR_CONTROLS.md), regenerated from raw timings in the factor_controls stage. See the [figure generator](../../analysis/merge/factor_figures.py) and [reduction field correction](PARALLEL_TAGS.md).
- [Tile case figure for the paper](../../work/tile-study.pdf) and
  [vector source](../../analysis/merge/figures/tile-change.svg). Panel A
  shows each published and held workload in its own recorded order for
  ONNX Runtime #11053. Orange diamonds mark confirmed regressions.
  Panel B forces both assignments in the #11187 code on FP32 input
  [1, 1, L] repeated 512 times along the middle dimension. Panel C times
  complete T5 decoder scoring at batch four. Its INT64 Tile expands
  [1, 1, L] to [4, L, L]. They have the same input-grid pattern across
  adjacent widths but different tensors and repeat factors. Dashed lines
  mark the 20% operator and 1% decoder margins. Whiskers in A and C can
  be narrower than their markers. The [script](../../analysis/merge/tile_figure.py)
  reads *ort_cells*, *rollback_cases*, *zoo_sites* and *zoo_transport*.
- [NMS workload figure](../../work/nms-study.pdf) and [SVG](../../analysis/merge/figures/nms-change.svg).
  Each thin line joins the same confirmation image at 1,000 and 4,000
  candidates per level on one detector. The confidence threshold stays
  at .001. Dark markers show the mean of the two confirmation medians.
  Savings are always against the parent under the same cap. The two
  models share both PR and images. The [script](../../analysis/merge/nms_figure.py)
  reads *nms_model_effects* and *nms_model_requests*.
- [NMS allocation figure](../../work/nms-boundary.pdf) and
  [SVG](../../analysis/merge/figures/nms-boundary.svg). For a fixed
  allocation policy, changing the number of disjoint proposals by one
  reverses the effect of #8766. Panels B and C use the static center
  condition. See [how the threshold moves](NMS_HEAP.md). The
  [script](../../analysis/merge/heap_figure.py) uses *nms_heap_effects*.
- [Three questions and the main findings in Chinese](../../analysis/merge/README.md)
  leads from the developer benchmark through a mechanical intervention
  to the model measurements. [Individual alerts and model cases](../../analysis/merge/CASES.md)
  links each of the 43 inputs and 20 model changes to the corresponding measurements.
- Read the [short paper briefing](../../work/merge-brief.pdf)
  or [Markdown edition](../../analysis/merge_brief_zh.md) first.
  It describes the research questions, core evidence, and limits of the
  merge recommendations.
- For the primary results, [one row per change](results/tables/change_index.csv)
  links each development test and selected alarm to its public evidence.
  [One row per workload](results/tables/workload_index.csv) links the
  original input, confirmation bounds, and raw timing paths. See the
  [data dictionary and quick counts](RESULT_INDEX.md), [overlap with the original pilot and project exclusions](PILOT_OVERLAP.md), [absolute margins](CRITERIA.md)
  and [simultaneous sensitivity check](SIMULTANEOUS.md).
- [Retention and aggregation](RETENTION.md) distinguishes passing every
  row, meeting the mean requirement, and finding no large regression.
  The [per-PR records](results/tables/retention_changes.csv) include the
  input indices responsible for the lower and upper limits. For the
  primary comparison filter method to *ordinary*. *joint* uses simultaneous
  bounds on the same rows. *both* checks the second old copy as well on
  I–M. See the [full-screen decisions](results/tables/retention_gates.csv)
  and [threshold counts](results/tables/retention_summary.csv).
- [Test-set size and aggregation](WIDTH.md) partitions leaks among the
  39 later admissions into coverage, alarm and aggregation failures. Compare
  the [same inputs and test counts](results/tables/width_summary.csv),
  inspect [individual two-row examples](results/tables/width_pairs.csv)
  and [per-PR counts](results/tables/width_cases.csv) or check the
  [best achievable threshold](results/tables/width_bounds.csv) at the same
  expected number of other blocks. Keep *scope=later* and *method=ordinary*
  for the main comparison. A rejected PR need not have a confirmed loss.

- The [Chinese report](../../analysis/merge_study_zh.md) links each page to
  machine-readable results and protocols. The [PDF](../../work/merge-study.pdf)
  has an internal directory and chapter bookmarks.
- Open [the local explorer](../../work/merge-explorer.html) in a browser to
  change the screen and threshold, compare budgets and inspect individual
  paired results. Expand the evidence for a selected change to see the
  original PR, merge or landing revision, body comparison level, snapshot
  hash and local submitter group. For the 16 I–M mapped examples the
  historical gate remains fixed as the simulated cutoff changes.
  The download retains both dispositions. For the six A changes with confirmed regressions the detailed
  results and export also show interleaved Git and extracted timings. All
  controls work offline. [One row per PR](results/tables/confirmation_cards.csv)
  gives the original gate and a representative alarm selected by the
  screening run alone. See [how confirmation costs are counted](ALERTS.md)
  and the [threshold sensitivity check](CRITERIA.md).
  Keep both HTML files together to follow links from a selected PR to the model viewer and back. These links use the original criteria. It also compares the selected policy to pure
  development speed cutoffs at the same unsupported-block budget. When
  the 2 µs option is enabled, both held alarms and confirmations require
  absolute as well as relative changes. At the primary development and
  regression thresholds, choose the I–M group for a second replay that
  charges for both follow-up measurements. It supports count and elapsed
  budgets. The selected PR shows each paid test under the continue rule.
  In the [test-count comparison](../../work/merge-explorer.html#width)
  vary the number of uniformly drawn rows to distinguish a missed input
  from a measured warning lost to averaging. It uses the fixed I–M
  admissions at 1.10× and 20% and has three confirmation criteria.
- Open [the model viewer](../../work/model-impact.html) to inspect full-model
  test results and local changes, switch baselines and export a PR group.
  It links each input to the original change, compares a matched site
  with the complete replacement and, for GroupNorm, adds stock timings.
  The first tab records the selected setting, threshold and baseline in
  the URL fragment. The second compares studies, with separate primary,
  complete, alternative-attention and later panels. Filter by the RQ1
  admission, local floor or number of active sites, inspect the public
  change and export the full-precision observations behind a matrix cell.
  Exclusions are visible but never treated as stable or neutral effects.
  The third tab plots measured eight-forward programs against estimates
  made before those measurements. Inspect each tested mixture, compare
  two submission orders and see which inputs are invalid. The policy
  comparison presumes separate resident graphs and resources. The fourth
  tab compares one warning per PR against workload-specific screens
  and traces the alerts to held model measurements. It distinguishes
  a warning about a change from a decision on its entire deployment.
  In the [fifth tab](../../work/model-impact.html#gn~resnet-288-1~curve~add_pct~11)
  inspect all 412 Git GroupNorm prefixes. Select a site to compare the
  predicted and measured full-forward change. The export includes the
  old-copy checks and zero-based group IDs. On screen, group numbers
  start at one.
- The primary tables are in [results/tables](results/tables). Original timing
  logs and build records are one level higher. Altered or interrupted attempts
  are quarantined under [attempts](attempts). [Control history](CONTROL_HISTORY.md)
  links the original failed equality test to its exclusion and reconstructs
  the preflight comparisons. No times from attempts enter any estimate. The reader can reproduce the
  archived analyses without any of the original repositories or models.

### Additional repositories and a known regression

[OneFlow and Paddle](FRAMEWORKS.md) contribute a separate set of 40
historical changes. [The protocol](FRAMEWORK_EXEC.md) records eligibility,
development and held inputs. The historical bindings use the same local
toolchain across each contrast. Keep [the results](results/tables/framework_changes.csv)
separate from the 174-change sample. Do not count controlled launch,
dispatch or measurement variations as further independent changes.
The [standalone report](../../work/framework-study.pdf) and [data
version](../../analysis/merge_framework_zh.md) also follow selected
historical implementations into additional contexts.
The [source correspondence audit](FW_LINEAGE.md) checks 200 extractions
at 40 actual landings, parents, common ancestors, PR heads and API bases.
It also reports an exclusion analysis for the five changes in which a
file read by the extractor differs. Keep the #32396 measurements tied
specifically to its actual landing.

- [Relative position bias](BIAS.md) uses constant lookup tables from
  classifiers. [The amended capture plan](BIAS_PANELS.md) splits the
  alternatives into two randomized panels after an untimed allocation
  failure. Make decisions against baselines from the same panel.
  [Matched deployment decisions](BIAS_BATCH.md) check how often the
  same lookup inputs yield conflicting model decisions across batch
  sizes. These post-hoc comparisons rerun with stage **bias_full**.
- [Activation replay](VTRACE.md) uses actual values and controlled
  replacements from the classifier site inventory. It evaluates isolated
  LayerNorm and Softmax. The PRs overlap the 40-change panel.
- [Next-token filtering](WARPER.md) substitutes historical TopK into
  a single call in an existing decoder endpoint. Original document IDs
  are hashed. A set plus a minimum is consumer specific. See [the count
  correction](WARPER_FAMILY.md) for the additional direct comparison
  against sorted output. This correction affects no measurements or labels.
- [PyTorch TopK](BOUNDS.md) follows a separate historical regression
  through its inverse change. It asks about reported and held inputs,
  [a resource intervention](RESIDENCY.md) on the loaded binary, and
  [region proposal selection](PROPOSALS.md). It does not add to either
  sampling frame. See the [case study](../../work/topk-case.pdf) and
  [its table links](../../analysis/merge_topk_zh.md).

### Controlled follow-up on all ten later regressions

[The crossed inputs](LATER_GRID.md) pair each confirmed loss in I–M
with a held gain using the fixed original menu. The 22 designs cover
100 scheduled or explicitly excluded combinations. Reuse equal settings
within PR, giving 82 distinct measurements per process. Neither these
inputs nor the previous [A and B crosses](CROSS.md) add to the sample
size. The measurement group and CPU stage are both *later_grid*. The
independent plan and recomputation include a check against the original
source grids. Use **python -m experiments.merge.later_grid_plan** to
inspect the frozen plan after rebuilding the main tables.

### One operator through a sequence of PRs

An additional longitudinal case tracks [five historical Torchvision NMS changes](NMS.md)
through public tables and matched dispatch and overlap controls.
A [fixed-coordinate follow-up](NMS_RANK.md) on #8766, designed after seeing
first-round NMS results, changes only a threshold or score order.
The [public-generator follow-up](NMS_SPREAD.md) translates the exact
boxes of five replay configurations. Both follow-ups are exploratory.
A separate
[detector experiment](NMS_MODELS.md) uses seven checkpoints and real COCO
validation images for inference. The history is outside the 174-change
denominator and the earlier model panels. Its source, input and build
manifests are generated by the same preparation commands. The additional
measurement groups are *nms*, *nms_spread*, *nms_rank*, *nms_models* and *nms_cap*.
Raw logs go under *results/nms_bench*, *results/nms_spread*, *results/nms_rank*
*results/nms_models* and *results/nms_cap*. Preserve the image and
checkpoint digests when collecting assets on another machine. The
[archived preflight](attempts/nms/README.md) includes an independent
example in which matching detector output hides an intermediate index
disagreement. No preflight images enter the formal comparison.
A [post hoc audit of reference checks](NMS_ELIGIBILITY.md) separates
mismatches on the old arm, the new arm and both arms. It does not
restore any comparison excluded by the detector protocol.
A [paired workload comparison](NMS_SENSITIVITY.md) asks which
configuration benefits more from the same PR. It compares the order
suggested by relative savings, microseconds saved and microseconds
normalized by old model time. Its 70 contrasts share the original
images and were chosen after observing RetinaNet.
The [cap-only follow-up](NMS_CAP.md) isolates the RPN proposal limit
for #8925 at the default final confidence threshold. It uses the next
36 validation images and pairs each high-volume RPN call with 19
interventions on boxes, scores and label assignment. Its questions were
chosen after the first detector results. The new images were locked
before measuring them. This is an extension of a single selected case.
A separate [peak allocation audit](NMS_PEAK.md) checks whether an
allocator peak changes within a site and during the enclosing forward.
The [single-model join](NMS_PEAK_JOIN.md) documents a reader correction.
It uses separate, untimed measurements of live PyTorch allocations.

A [host allocation control](NMS_HEAP.md) compares #1704 and #8766 on
the same one-box perturbations. Use the *nms_heap* measurement group
and the matching offline stage. In addition to the unmodified environment,
three process-local allocator settings move the allocation boundary near
32 MiB on this Linux host. Do not override LD_PRELOAD or GLIBC_TUNABLES
for this experiment. Generated inputs do not extend the detector sample.
Each of the twelve processes uses the previously built NMS extension.
These diagnostic settings are only for the experiment, with no persistent
system changes.

After the detector and cap groups have finished, the
[coordinate control](NMS_OFFSET.md) can recapture the same inputs. The
*nms_offset* measurement group and offline stage check every #8925 branch
switch against the original records and look for two-box examples of a
selection disagreement. The probes supply no new speedup or regression
classification. The original failed cases remain in the study.

### Prefixes of a historical optimization

[GroupNorm scope replication](GN_PREFIX.md) replays Liger #1112 from
Git on three full models, eight settings, two submission modes and
the original release extraction. Run **python -m
experiments.merge.gn_prefix_plan --source** to validate the pinned
requests. For the commissioning run, pass **--smoke --run 0 --model
NAME --out PATH** to **python -m experiments.merge.gn_prefix** for each of
resnet, bit and unet. Use a separate directory for these logs. Check them
with **python -m experiments.merge.gn_prefix_report --smoke PATH**.
Use measurement group and verification stage **gn_prefix** for the study.
The [memory amendment](GN_MEMORY.md) documents the two larger ResNet
batches, which repeat their own controls in three groups of independent
graph pools, and both errors encountered in preflight.

The first offline reductions required two reader corrections, one to
[join branch flags to launch records](TUNING_JOIN.md) and one to
[look up review settings by a one-column key](REVIEW_TUPLE.md).

### Decode lengths from two public workloads

[Trace weighting](TRAFFIC.md) measures LMDeploy #3510 over every
observed decode length locally and a stratified sample in two complete
models. The Code and Conversation token counts come from
[Microsoft Azure](https://github.com/Azure/AzurePublicDataset/blob/77ed9f007086c68a9780a2091a1259523fef508d/AzureLLMInferenceDataset2023.md)
under CC BY. See Patel et al., [Splitwise](https://www.microsoft.com/en-us/research/publication/splitwise-efficient-generative-llm-inference-using-phase-splitting/),
ISCA 2024. Raw prompts are unavailable. The derived tables retain just
aggregate length counts. The VCSum texts provide substitute token IDs.
Run **python -m experiments.merge.traffic_design** after preparing the
weights to reproduce the histograms and sample plan. Use **traffic** as
measurement group and verification stage. No project counts change.

## One more upstream project with paired public timings

[LightLLM](LIGHT.md) adds an independent repository with a [complete
title screen](light_frame.csv), [attributed submitter groups](light_changes.csv),
[published input timings](light_origins.csv) and [selected source regions](light_sources.csv).
Keep five paired changes by one submitting account separate from one
approximate case. Preserve the earlier panels and denominators. These
[inputs](light_grid.csv) and [seven schedules](light_order.csv) were fixed
before local GPU preflight. See the [diagnostic naming correction](CONTROL_FIELDS.md).

A [greedy selection integration](GREEDY.md) replaces the single final
selection in five real decoders. Compare selection in isolation, immediately
following the producer and in the complete forward. Forecast the new model
effect from the old forward and selector measurements, then evaluate the
forecast on disjoint document groups. This is a model follow-up on one
of the same PRs. No extra independent changes.

Use **prepare sources** to populate the Git objects and **prepare models**
to build the local input cache. Use the **light** and **greedy** measurement
groups. Rebuild both using **python -m experiments.merge.verify --stage
light greedy**. Independently check results with no GPU or package imports.

```bash
python3 -I -S experiments/merge/check_light.py
python3 -I -S experiments/merge/check_greedy.py
```

[Additional replication tables](DEVICE_PANELS.md) extend the [board
plan](DEVICES.md) to the two frameworks, perturbations of public inputs,
LightLLM and the greedy integration. Verification stage **device_panels**
rebuilds the A100 fields and leaves GH200 and RTX 6000 Ada fields empty.
The [three-test comparison and dispatch studies](DEVICE_CONTROLS.md)
use the same format in stage **device_controls**.

## Independent extension in two additional frameworks

[The focused report](../../work/framework-study.pdf) and its
[linked tables](../../analysis/merge_framework_zh.md) describe a
separate sample from OneFlow and Paddle. See [sampling](FRAMEWORKS.md),
[measurement and validity](FRAMEWORK_EXEC.md) and
[paired developer evidence](FW_EVIDENCE.md). Among 40 attempted changes,
37 have all 17 core tests valid. Of the 22 changes meeting the anchor
speedup, eight regress on other inputs. The stricter requirement of
a speedup on every matched published and local input admits six, three
of which regress. Reproduction of a printed table must not be confused
with knowing the exact tests that ran before a project merged a change.

- [Alternative call schedules](BURST.md) retain the original admission
  decision for matched comparisons. [Equal budgets](FW_BUDGETS.md)
  compare first actionable alarms and charge graph capture.
- [Device attribute reads](PROPERTIES.md) separate the cost of host
  submission from the primary graph measurement.
- [Launch geometry](GEOMETRY.md) and [execution routes](FW_DISPATCH.md)
  describe additional shape and path interventions.
- [Relative position tables](BIAS.md) and [next-token filtering](WARPER.md)
  specify where historical operators are substituted in pretrained
  inference. Repeated sites and parameter settings do not add PRs.

- [Activation replays](VTRACE.md) compare input substitution and
  [paired ratios](VTRACE_PAIRS.md) for the historical LayerNorm and
  Softmax changes. [Observed launch coverage](PATH_COVERAGE.md) asks
  whether every representative of a group will reveal the loss.
  [TopK permutations](TAIL_ORDER.md) keep scores, addresses, graph and
  expected result fixed while changing the order of excluded values.
  [Compiled choices](TOPK_SWITCH.md) separate block size from candidate
  list capacity at a fixed input, using the same historical device functions.
  [Tensor rank](PD_RANK.md) varies shape metadata within the one-line
  dispatch fix, preserving the activated entries, storage and output.
- [Shifted-window Softmax](SHIFT.md) changes the score penalty on a
  fixed mask in eight Swin networks. The [site selection comparison](SHIFT_REPLAY.md)
  uses only unmodified scores at the same test count per shape. The
  [whole-network intervention](SHIFT_FULL.md) compares the actual mask
  sites with their complement, retaining both numerical and timing checks.
  Reproduce these two measurement stages with **--group shift shift_full**.
  [Numerator interventions](SOFT_ROUND.md) change the input to the final
  division after the exponential and summation. Use **--group soft_round**.
  [Static branch sites](ROUND_LISTING.md) are checked against disassembly
  digests. [Valid and discarded columns](SOFT_PAD.md) uses two device
  scalars, a widened untimed check and an early guard. Use **--group soft_pad**.
  [Testing edits on complete networks](SOFT_SCOPE.md) compares three
  experimental source changes with both the historical parent and merge
  on eight Swin models. Use **--group soft_scope**. These edits contribute
  no new PRs to the study.
- [Matched budgets for model prediction](SHIFT_BUDGET.md) enumerate
  equally sized Swin site sets using the original scores. [TopK list
  refills](TOPK_STEPS.md) replay the source algorithm against input
  and result digests. These two analyses were added after the timings.
  [Equality at a timing threshold](TIMING_EDGES.md) records the exact
  comparisons and their effects on the secondary summaries.

### Adding a failing case to the original benchmark

For PRs with comparable measurements on published inputs,
[augmentation](AUGMENT.md) keeps each original local panel and tries all
65,535 nonempty subsets of 16 additional workloads. This changes the
question addressed by [the held-only analysis](WIDTH.md). The same
input subsets enter [the total-time sensitivity](AUGMENT_SUM.md).
The reference is the historical parent of each change. The two
extension cohorts are separate, and no inference about recorded CI
decisions follows from the hypothetical rules. See the
[figure](../../work/merge-augmentation.pdf), the
[per-PR bounds](results/tables/augment_panels.csv) and
[total-time results](results/tables/augment_sum_panels.csv).
[One further row](ADD_ONE.md) checks all 524,288 single additions per
panel and counts distinct orders with a confirmed slow input retained
through a rejection followed by a pass. Try [before](../../work/merge-panel.html#46170/12,13,16/g)
and [after](../../work/merge-panel.html#46170/2,12,13,16/g) for GroupNorm.
The [summary](results/tables/add_one_panels.csv) includes panels without
such a reversal. The simultaneous witness is rare on a random order.
Rebuild from the complete archive with verification stage **augment**.
[Try any measured subset](../../work/merge-panel.html) offline. The
selector shows paired intervals, summed marginal times and all
supplemental combinations minimizing the two scores by size. Rebuild
with **python analysis/merge/augment_view.py** and run
**python analysis/merge/check_panel.py** in the report environment.
The check exercises 578 size and metric choices across 17 panels,
individual toggles, empty selections and reloads with no network.

### Single-argument perturbations of the published examples

[The input generator](NEIGHBORS.md) revisits the same 9 and 8 changes
in the two published panels, covering 171 original inputs and 2,284
unique supplemental inputs. A unit reversal requires a gain on the
specific published row and a slowdown after changing one argument by
one. Keep [paired uncertainty](NEIGHBORS_LIMITS.md) separate from an
absence of evidence. Compare [equal-count and equal-time policies](NEIGHBORS_BUDGET.md)
and [actual two-test supplements](AUTHOR_ORDERS.md). In the latter
experiment each policy tests the public examples before its extra inputs
in a separate process. Keep the earlier admission fixed. Count unique
changes, even with many opportunities to detect a loss.

The measurement groups **neighbors** and **author** run in that order.
Use verification stage **author** for both offline analyses, or
**neighbors** for the full-grid experiment alone. The standalone
[checks](CHECK_NEIGHBORS.md) take the fixed public admission records
as input. For this snapshot, see [the 18-page study](../../work/neighbors-study.pdf)
and [table links](../../analysis/merge_neighbors_zh.md). The optional
**bundle --neighbors** command also expects the unmeasured extensions
listed below.
The new data do not turn the original case studies into unseen PRs.

A paused [follow-up audit](TOPK_GUARD.md) concerns a failed numerical check on
one extra Paddle TopK input. The **topk_guard** group runs a separate,
untimed forward comparison after both sweeps. The same verification
stage compares all seven repeated seeds to the original logs.
An independent reader (**python3 -I -S experiments/merge/check_topk_guard.py**)
replays the block's five-element lists. No samples are relabeled.

A [matched count study](BALANCED.md) applies the same confirmation rules
to the 272 earlier holdouts and 2,271 fresh descriptors. Compare each
list on its own and allocate half the budget to each list. Verification
stage **balanced** depends on **neighbors** and **augment**. The standalone
check uses conditional probabilities of reaching each test position to
verify the first-alarm calculation.

The [untimed domain correction](NEIGHBORS_PREFLIGHT.md) changes only
the proposed minimum width at k = 5,000 on #40941. Protocol originals
are preserved beside the corrected measurement list.

### Planned controls for powers of two

The [matched three-test study](TRIPLETS.md) starts from the public
dimensions of the same 17 changes and the five paired LightLLM changes.
Compare the values immediately around a power of two with those around
two controls at the same distance below and above. Test each fixed
strategy on the same nine possibilities and integrate over every
uniform order up to the same cap. Keep cases with prior descriptor
overlap separate. Each PR contributes one draw of a nine-input set.

Replicate with **measure --group triplets** and stage **triplets**
in the verifier, which requires the upstream neighbor and LightLLM
data. The independent checker reads the prior inventory and gates,
validates all nine inputs per set, and uses hypergeometric identities
for the uniform budget. The primary report is conditional on eligible
settings, with an explicit missing opportunity for #1853.

### Planned dispatch and RMSNorm controls

The [dispatch experiment](UNIT_DISPATCH.md) covers both changes
with a confirmed reversal after a single integer step. The intervention
retains the same device code and changes the host selection only.
The original software build and CUDA architecture are fixed.
Use **prepare build --only unit_dispatch_build** with the framework
sources and historical builds, followed by **measure --group unit_dispatch**
and verification stage **unit_dispatch**. Figure inputs are grouped by
*seen*, *contrast* and *predict*. The second side of the RMSNorm test
has a separate *other_side* label in pair summaries.

The [RMSNorm follow-up](RMS_MODELS.md) studies the additional change
selected by the perturbation sweep. Keep its two eligible checkpoints
apart from the original eight deployment changes. Use the same framework
and dispatch builds, checkpoints and inputs as the warper study, then
**measure --group rms_model** and verification stage **rms_model**.
The standalone checker verifies routing and both weight alignments at
every site and counts model comparisons excluded by the logit rule.

### From the public panels to the consumer

[The deployment analysis](PUBLISHED_MODELS.md) keeps all eight original
public-panel changes with a confirmed loss in their historical 16-input
tests. [CoaT](COAT.md) adds a consumer of non-final-axis Softmax. Fetch
and verify its eight weight files with **python -m experiments.merge.coat_assets --fetch**
on the measurement copy. Reconstruct the activation census with the same
module without arguments. Use measurement group **coat** for preflight
and data collection. Offline, verification stage **coat** recomputes the
Softmax results and **published_models** includes the other consumers.

~~~bash
python3 -I -S experiments/merge/check_neighbors.py
python3 -I -S experiments/merge/check_author_orders.py
python3 -I -S experiments/merge/check_balanced.py
python3 -I -S experiments/merge/check_published.py
~~~

The final script independently checks CoaT execution graphs, batch
decisions and the assignment of results to the eight changes. Checks
for the other consumers use their published decision tables in that
script. The main verifier regenerates those tables from original logs.

The paired [CoaT packing analysis](COAT_LAYOUT.md) reuses these
15 timed processes. It compares old and new models directly between
packings, including a separate flag for agreement with unmodified timm.
Use verification stage **coat_layout** and the independent check
**python3 -I -S experiments/merge/check_coat_layout.py**. The [figure](../../work/coat-layout.pdf)
is produced by [coat_figure.py](../../analysis/merge/coat_figure.py).

An additional [joint ledger](PUBLIC_CHAIN.md) follows all seventeen
admissions from published timings to local perturbations. It identifies
how often a pair of actual tests flags the PRs with a model slowdown
in this selected sample. Stage **public_chain** depends on **author**
and **published_models**. Build the offline page with
**python analysis/merge/review_flow.py**. Its table compares three rounds
of each policy under six budgets for the public-first tests and a replay
of the same selected inputs. **--original** keeps the first 552 model
outcomes. **--complete** adds the 72 supplementary outcomes below. The
browser check verifies the table, all 4,896 decisions, the linked model
settings and navigation. The default is complete when the combined
ledger exists.

### Paused follow-up on nine further changes

The [complementary model study](UNFLAGGED.md) follows the remaining
eight changes alongside [RMSNorm](RMS_MODELS.md). The initial split
into eight and nine depends exclusively on the original 16 tests. A
subsequent neighborhood result does not move a change across groups.
Use the same language and detection checkpoints as above. Stage the
[additional vision inputs and weights](unflagged_weights.csv) on CPU
and measure **unflagged** under the GPU lock. Rebuild with verification
stage **unflagged**. The independent audit reads the 14 dry runs and
42 timed runs with the standard library.

~~~bash
CUDA_VISIBLE_DEVICES="" python -m experiments.merge.unflagged_assets --fetch
python3 -I -S experiments/merge/check_unflagged.py
~~~

[The combined model ledger](CONSUMER_COVERAGE.md) determines coverage
once per PR. It preserves separate numerical gates, current exclusions
and an equal-count sensitivity calculation. Rebuild with verification
stage **consumer_coverage** after **unflagged**, **rms_model** and
**published_models**. Its 624 planned settings contain the original
552. Never add these two denominators. The [paired alarm study](CONSUMER_WARNINGS.md)
follows first alerts in the 408 actual orders through the same ledger.
Rebuild both stages and check the 624 assignments with

~~~bash
python -m experiments.merge.verify --stage consumer_warnings consumer_uniform --jobs 4
python3 -I -S experiments/merge/check_consumer_coverage.py
python3 -I -S experiments/merge/check_consumer_warnings.py
python3 -I -S experiments/merge/check_consumer_uniform.py
python3 -I -S experiments/merge/check_published_points.py
~~~

[This sensitivity analysis](CONSUMER_UNIFORM.md) asks whether every
observed request group points in the same direction. It requires both
parent copies and both confirmation processes and uses a multiplicity
allowance over the 624 settings and two directions. The additional
[estimate check](PUBLISHED_ESTIMATES.md) records the point estimates
for the three later PRs. The original decision ledgers remain intact.

After all 624 measurements, the planned coverage figure can report the number of
opportunities to observe a loss. The 1% model margin and the 20% local
margin answer different questions. A matching PR links the experiments,
without identifying a particular call as the cause. For the original
eight, the model experiments followed the initial local discoveries.
Keep the nine subsequent deployments separate in any comparison.

### Separating invocation mode and timer

[Matched LightLLM clocks](LIGHT_CLOCKS.md) remeasure both changes that
regressed under ordinary invocation. Retain every original input and
the same six published examples. Compare direct calls and graph replays
using a common clock, then supply reused buffers or bind the resolved
launch arguments outside timing. Use measurement group **light_clock**
and the like-named verification stage. A separate standard-library
reader is available as **python3 -I -S experiments/merge/check_light_clock.py**.

The historical NF4 comparisons in [BNB](BNB.md) are part of the
**extras** measurement group, with the other [reduction](REDUCTIONS.md)
and [read/write](SPLIT.md) interventions. The [crossed follow-up](FORWARD_CLOCK.md)
measures the same invocation on two clocks. Regenerate its document
checks with **python -m experiments.merge.clock_inputs**. Run measurement
group **forward_clock** after **extras**, followed by verification stage
**forward_clock**. A [standard-library cross-check](check_clock.py)
uses the original blocks to compare eager execution and graph replay.
Apply the same comparison on a [single in-model MLP](MLP_QUEUE.md)
using the **mlp_queue** measurement group and verification stage.
The preflight checks test whether all work reached the host submission
point while the first device event was still pending.

~~~bash
python3 -I -S experiments/merge/check_clock.py
~~~

### Completed FBGEMM experiments on segment boundaries

The [index check](BAGS.md) tests two related FBGEMM landings with an
opt-in thread-per-bag path. The [integer reduction](SEGMENTS.md) tests
a separate change, also in FBGEMM. [The cross-check](SPARSE_TRANSFER.md)
links matching boundary arrays and contrasts. All three are mechanism
studies with known selection rules, outside the earlier PR frequencies.
We also check the later upstream skew generator against the realized
arrays. The same directed graph can produce several workloads.

Use the sources, models and build steps below, or prepare this case
separately in a fresh measurement copy. **MERGE_CACHE** holds the
graph files. The source checkout is **BAG_REPO**, by default the
fbgemm directory beside the cache. Keep the same PyTorch and CUDA
environment and the same GPU architecture.

~~~bash
python -m experiments.merge.bags_source --fetch
python -m experiments.merge.bags_skew
python -m experiments.merge.segments_source --fetch
python -m experiments.merge.bags_graphs --fetch
python -m experiments.merge.bags_build
python -m experiments.merge.segments_build
bash experiments/merge/locked.sh python -m experiments.merge.measure --group bags segments --run
~~~

The offline check uses **python -m experiments.merge.verify --stage sparse_transfer**.
The [matched intervention protocol](MAPPING.md) and [build and run guide](RQ_EVIDENCE.md)
cover the additional control panels for two of these changes, Repeat and Tile.
To distribute the two small readers with the nine measurements and three
preflights for the original FBGEMM panels, use **python -m experiments.merge.bundle --sparse**.

~~~bash
sha256sum --quiet -c FILES.sha256
python3 -I -S experiments/merge/check_bags.py
python3 -I -S experiments/merge/check_segments.py
~~~

The [case study](../../work/sparse-study.pdf) covers the original example
shapes, interventions, graph measurements and an [English figure](../../work/segment-layout.pdf).
Verification stage **device_extra** writes the additional cross-device
keys, including FBGEMM, CoaT, the additional consumers and LightLLM
timers. They contain the A100 results. Leave the other devices empty
until they are measured. After measuring the deferred A100 groups, build the 17-table package
with **python -m experiments.merge.bundle --boards**. Its [alignment check](DEVICE_EXTRA.md)
works with Python 3.12 and a separately filled copy of any one table.

## Research record

The project author supplied the pilot, feedback and research outline. For
this extension, OpenAI Codex helped design and implement the workloads and
control experiments, run and monitor the measurements, classify public PR
evidence, write the analysis and checks, and prepare the Chinese reports.
This description applies to this extension. Source attributions and pinned
upstream revisions are retained in the data and protocols. The kernel
generation workflow from the earlier project is background only.

Treat review annotations and the correspondence between public examples
and local workloads as one assisted coding pass. Verify the cited threads,
projections and exclusions before publication. Local numerical checks
do not establish that an upstream project's CI ran the same test. A
measurement on this host cannot by itself establish a production incident.

## CPU-only verification

The **--a100** command checks the list in **a100_stages.txt** and rejects
extra tables as well as missing ones. The remaining examples describe
replication of individual studies and the complete plan.

For an independent raw-to-count check requiring just Python 3.12, run

~~~bash
python3 -I -S experiments/merge/recheck.py
python3 -I -S experiments/merge/check_retention.py
~~~

For just these two commands there is a [compact timing archive](PRIMARY.md).
Build it from the full study with **python -m experiments.merge.bundle --timing**.

The first script follows the index assignments and exclusions, recomputes the
timing gates from 206,088 matched pairs and verifies the intervals
without importing the study or the statistical packages. The
[scope and rank derivation](RECHECK.md)
distinguish this check from the complete pipeline below. The second
script rechecks the per-PR aggregate decisions and performance bounds
using exact products on the recovered paired ratios.

**python3 -I -S experiments/merge/check_width.py**
also checks 39 × 65,535 nonempty subsets directly using the verified input
ledger. It checks the optimality of the 48 ordinary threshold bounds by
supporting lines, independently of the upper hull implementation.

For the three research questions together, build the
[five independent checks](SMALL.md), [Tile reader](CHECK_TILE.md),
[augmentation reader](CHECK_AUGMENT.md) and
[operator and language-model checks](CHECK_CORE.md) with **python -m experiments.merge.bundle --evidence**.
This adds the complete later grids on ten PRs and all eight Git GroupNorm
deployments to the primary timing audit, plus the Tile case with its
figure, three self-contained HTML pages and the 15 historical framework logs.
The research note and twelve logs for the GroupNorm, attention and SwiGLU checks are also included.
Run the first three checks above, followed by these five commands.

~~~bash
python3 -I -S experiments/merge/check_grid.py
python3 -I -S experiments/merge/check_trajectory.py
python3 -I -S experiments/merge/check_tile.py
python3 -I -S experiments/merge/check_augment.py
python3 -I -S experiments/merge/check_core.py
~~~

For the [NMS controls](CHECK_NMS.md), use **python -m experiments.merge.bundle --nms**
to build a separate archive. In that archive or the full project,
**python3 -I -S experiments/merge/check_nms.py** checks both NMS figures
and the pair-level FP32 decisions against the raw logs.

For the [OneFlow and Paddle extension](CHECK_FRAMEWORK.md), build
**python -m experiments.merge.bundle --framework**. For the historical
PyTorch TopK case build **python -m experiments.merge.bundle --limits**.
The specialized archives support these independent checks, respectively.

~~~bash
python3 -I -S experiments/merge/check_framework.py
python3 -I -S experiments/merge/check_consumers.py
~~~

~~~bash
python3 -I -S experiments/merge/check_limits.py
~~~

Use a Linux shell from the project or unzipped archive root. The experiment
used CPython 3.12.3. With Python 3.12 available, set up a small environment
once. The analysis itself works offline.

~~~bash
python3.12 -m venv .venv-audit
. .venv-audit/bin/activate
python -m pip install -r experiments/merge/audit-requirements.txt
python -m unittest discover -t . -s experiments/merge -p 'test_*.py'
python -m experiments.merge.verify --a100 --jobs 4
~~~

In the distributed archive, running the following command **before editing
anything** also validates the included bytes against its manifest.

~~~bash
sha256sum --quiet -c FILES.sha256
~~~

The verifier copies the necessary sources to a new temporary workspace,
copies raw inputs, hides CUDA and sets empty model/cache paths. It runs each
analysis in its own process with assertions enabled. It compares the relative
paths and SHA-256 of all regenerated tables, and reports the first differing
fields when possible. It does not rewrite the published files. Avoid Python
optimization flags, which disable invariants. For smaller checks choose
individual analyses. The default runs one CPU analysis at a time. Add
**--jobs 4** to run up to four independent stages concurrently. Both
modes check the same output bytes. Try these commands

~~~bash
python -m experiments.merge.verify --stage core bridge
python -m experiments.merge.verify --stage index criteria retention width --jobs 4
python -m experiments.merge.verify --stage index_effect
python -m experiments.merge.verify --stage nms nms_spread nms_rank nms_models nms_cap nms_heap nms_offset --jobs 3
python -m experiments.merge.verify --stage replica
python -m experiments.merge.verify --stage checkpoint checkpoint_forward address_transfer
python -m experiments.merge.verify --stage radix scaled warp ggml topk suite submit ort rollback zoo spread granule aten joint guard soft score_path score_fp sdpa_internal sdpa_link lanes lm recurrence catalog flat family portability frontier alerts criteria reviewed charge accounts timeline review_fix split_grid decode_history prompt_geometry
python -m experiments.merge.verify --stage snap packing gat chain predecessor preceding_inputs order_review dispatch_trace flash_tiles backend later_transfer landing later_lineage device_review review_coordinates later_grid anchors
python -m experiments.merge.verify --stage mechanisms divisibility tile int4
python -m experiments.merge.verify --stage reductions split bnb routed trace w8
python -m experiments.merge.verify --stage sites position stock rollout gn_prefix traffic transfer mix mix_decode mix_support tuning decode_split decode_heads head_exact control_history model_pairs deployment_warnings device_model
python -m experiments.merge.verify --stage kv dtype prefill long long_transfer request
python -m experiments.merge.verify --stage integrity
~~~

The stage list and exact invocations are in [verify.py](verify.py). The
optional flag **--publish** copies newly computed CSVs into the specified
results tree. Reserve it for an analysis change or a new data copy. It
overwrites tables of the same names. Never use it to repair a mismatch.
Keep raw inputs unchanged. To inspect the input/plan fidelity of the frozen
A100 rollout, run **python -m experiments.merge.rollout_design** against the
original archive.

## How to read a record

| Item | Meaning |
|---|---|
| study, id, index | Experiment frame, implementation-pair ID within frame, and row within pair. An ID in A is an IBM release index. It need not equal a PR number. |
| url, pr | Repository-qualified identity and PR number. Join on the canonical URL in the [evidence ledger](results/tables/changes.csv), with the documented cuML alias. |
| dev, documented | Chosen development case and presence in the selected external parameter source. These properties differ. |
| run 0 | Screen. Use it for eligibility and alarms. |
| runs 1, 2 | Fresh confirmation processes. No averaging a screen into its own confirmation. |
| ratio, delta | Median paired new / old time, and median paired new minus old time in µs. Ratios can differ from quotients of marginal medians. Speedup is the reciprocal of the ratio. |
| valid, exact | Pass the relevant numerical checks, and separately whether values were identical. See each study's own numerical criterion. |
| primary | Complete, eligible PR at the simulated gate. Most arms use one case with speedup at least 1.10. E uses the designated developer panel. |
| harmed | For a valid kernel input both confirmation lower bounds on the ratio exceed 1.20. Count a primary PR once if it has any such held-out input. |
| hit, located | A policy's first alarm is on a confirmed PR, or more strictly on a confirmed case of that PR. A miss is conditional on tested data. |
| model direction | The primary full-model margin is ±1% with an independent old graph's stability check. A failure to clear a margin can be unresolved or bounded inside the band. |

Raw timing files use gzip-compressed JSON lines. A standard run starts
with an **env** record and ends with **done**. The **samples** object maps
each implementation to a sequence of times. Entry j in every sequence
shares block j, with actual randomized order logged. Check the protocol for
sample units of alternative timers, inner counts and whether the workload
was redrawn or the request graph replayed. The setup and invocation costs
are separate, usually in seconds. A screen threshold is a study decision.
Use the evidence tables to assess what is known about developer tests.
Historical records in experiments/pilot have different contracts.

## Selection and exclusions

| Frame | Source | Design and files |
|---|---|---|
| A | Released benchmark, 60 paired changes out of 160 tasks | [Design](COHORT.md), [frame](frame.csv), [inputs](workloads.csv), [pilot overlap](BRIDGE.md) |
| B | 34 FlagGems PRs including failures and one withdrawal | [History](HISTORY.md), [withdrawal](WITHDRAWAL.md), [revisions](history.csv) |
| C | 6 historical FlashInfer comparisons | [Dispatch](DISPATCH.md), [revisions](dispatch.csv) |
| D | 14 attention file history comparisons | [Lineage](LINEAGE.md), [search](lineage_frame.csv), [revisions](lineage.csv) |
| E | 6 CUDA comparisons, including a second test of an A change | [Native](NATIVE.md), [revisions](native.csv), [eligibility results](results/tables/native_prs.csv) |
| F | 3 additional forward changes in FLA and bitsandbytes | [Search](REPLICATION.md), [inputs](REPLICATION_INPUTS.md), [records](replication.csv), [tables](results/tables/replication) |
| G, H | NVIDIA CUB sorting and reductions. Separate sampling and test units | [Radix sort](RADIX.md), [comparator build](RADIX_CONTROL.md), [matched lengths and equivalent ranges](SCALED.md), [warp-level reductions](WARP.md) |
| I | 9 additional changes to llama.cpp CUDA row operations | [Protocol](GGML.md), [withdrawal and capture exclusions](GGML_AMENDMENT.md), [screening history](ggml_frame.csv), [revisions](ggml_revisions.csv), [public parameters](ggml_public.csv), [full TOP_K runner](TOPK.md), [timed graph reuse](SUBMIT.md) |
| J | 20 ONNX Runtime tensor changes, 12 operators | [Selection](ORT.md), [contract](ORT_EXEC.md), [source ledger](ort_revisions.csv), [public examples](ort_public.csv), [grid](ort_grid.csv), [Tile repair and functional tests](ROLLBACK.md), [public inference graphs](ZOO.md), [model replay](ZOO_REPLAY.md), [paired lengths](ZOO_CONTRASTS.md), [T5 interventions](SPREAD.md), [short operation controls](GRANULE.md) |
| K | 8 landed PyTorch ATen CUDA forward changes | [Selection and adapters](ATEN.md), [commit screen](aten_frame.csv), [source ledger](aten_revisions.csv), [public inputs](aten_examples.csv), [workload protocol](ATEN_EXEC.md), [grid](aten_grid.csv), [architecture census](FLAT_CATALOG.md), [paired parameter placement](FLAT.md), [additional model selection](FAMILY_SELECTION.md), [replication in eleven classes](FAMILY.md), [cross-architecture screening](ADDRESS_TRANSFER.md), [frozen predictions](address_predictions_frozen.csv), [published weights](CHECKPOINT_LAYOUT.md), [GPU placement](CHECKPOINT_FORWARD.md), [node API amendment](GRAPH_DRIVER.md), [Softmax interventions](SOFT.md), [predicted cutoff](SOFT_CUTOFF.md), [language model exposure](SCORE_PATH.md), [mask adaptation](SCORE_MASK.md), [matched FP32](SCORE_FP.md), [K/V buffer amendment](SCORE_MEMORY.md), [native SDPA intervention](SDPA_INTERNAL.md) |
| L | 7 additional landed PyTorch forward changes in separate files | [Selection](LANES.md), [screen](lanes_scope.csv), [revisions](lanes_revisions.csv), [public inputs and proxies](lanes_examples.csv), [grid](lanes_grid.csv), [detection rules](LANES_EXEC.md) |
| M | 8 LMDeploy changes, six paths and one author account | [Sampling](LMDEPLOY.md), [first parents](lm_frame.csv), [revisions](lm_pairs.csv), [module hashes](lm_modules.csv), [cases](lm_grid.csv), [rules](LM_EXEC.md), [singleton page-table strides](LM_STRIDE.md), [SM80 prefill interventions](FLASH_TILES.md), [historical paths in Qwen](BACKEND.md), [inactive path and recorded exactness checks](BACKEND_RECORD.md), [pairing the unmodified decoder](BACKEND_TUNER.md), [crossed warp configurations](TUNING_CONTROL.md) |

I–M add 52 distinct PRs from four repositories to the A–F inventory.
[PR tips and actual mainline versions](LATER_LINEAGE.md) checks 52 pairs,
including the 9 paired public passes. The strict exclusion of all changes
with mismatched recorded inputs, including any difference under ggml,
retains 8 development counterexamples and all 3 paired ones.
[First containing release or source tag](LANDING.md) separates a landed implementation from a shipped file.
[Submission groups](ACCOUNTS.md) separately count disjoint repositories and
accounts and bound the effects of retaining one admitted change per account.
[Review timelines](TIMELINE.md) distinguish dated numerical comparisons,
reported tradeoffs, risks and changes to early proposals.
[During-review interventions](REVIEW_FIX.md) replay the actual draft and
two corrective commits of SGLang #47410, counted as a single change.
[Schedule controls](SPLIT_GRID.md) hold the runtime binary fixed while
changing the number of first-stage programs and compare the result with
historical stride specializations and one-program-per-partition controls.
[Subsequent changes and an external bug report](DECODE_HISTORY.md) link
the same path to SGLang #56818 and compare five source files against
the parent and v1.0.1 operator snapshots.
[Long prefill with matched inputs](PROMPT_GEOMETRY.md) uses the same
attention values at head widths 64 and 128 and holds the compiler fixed.
The follow-up distinguishes changes on either side of vLLM #16828.
[Choice of developer input](ANCHORS.md) varies which published sizes count toward admission.
[Review evidence](REVIEW_EVIDENCE.md) distinguishes GitHub merge records,
verified first-parent landings, public measurements and locally mapped inputs.
With the one cross-frame duplicate removed, A–F and I–M have 174 different
PR URLs including failed attempts and withdrawals. Only records passing
the frame-specific eligibility checks and development gate enter the
corresponding regression denominator. Use the separate CUB studies for G
and H.

Within A, the previously studied PRs, short lists and first-time PRs are
flagged separately. A–F have 123 comparisons, 122 distinct URLs. Their
samples are dependent and were chosen in different ways. The two
historical changes in E in the same lineage, for instance, can share the
original problem. No pooled estimate of population risk is intended.
For later directed follow-ups use the corresponding protocol. They do not
enlarge the primary denominator. See [identity and evidence](EVIDENCE.md),
[releases](SHIP.md), [developer grids](PANELS.md), [external comparisons](EXTERNAL.md),
[functional tests](TEST_ORIGIN.md), [CI](CI.md), [field cases](FIELD.md) and
[adapter amendments](AMENDMENTS.md). The main [PR](results/tables/prs.csv)
and [input](results/tables/pairs.csv) tables cover A–D. E and F remain separate.

## Additional checks on the same changes

| Follow-up | What is tested | Key evidence |
|---|---|---|
| N | Actual tests and perf workloads in llama.cpp | [Archived CI](SUITE_CI.md), [A100 replay](SUITE.md), [checks](SUITE_CHECKS.md) |
| O | PyTorch repeated indices on 10 real graphs and matched controls | [Scope and grid intervention](SNAP.md), [sources](snap_sources.csv), [grid](snap_grid.csv) |
| O2 | Within-block placement and row assignment across loop steps | [Crossed design](PACKING.md), [assignment checks](packing_design.py) |
| P | CSR and COO inference with an adapted GAT checkpoint | [Model and caveats](GAT.md), [pinned assets](gat_assets.csv), [requests](gat_grid.csv) |
| Q | All 23 K–M changes under four timing regimes | [Design](CHAIN.md), [child graph validation](chain_driver.py) |
| R | Index latency and memory for actual MoE routing records | [Semantics](DISPATCH_TRACE.md), [requests](dispatch_trace_grid.csv), [interventions](dispatch_trace_variants.csv) |
| S | Fixed test budgets including the cost of confirmation | [Exact finite-panel calculation](CHARGE.md), [implementation](charge.py), [exhaustive cross-check](test_charge.py) |
| T | Randomized assignment of the previous implementation, with both duplicate controls | [Design](PREDECESSOR.md), [schedule](predecessor_design.py), [validation](predecessor_check.py), [I–J extension with a review replay](PRECEDING_INPUTS.md), [policy check](order_review.py) |

The GAT study uses real features and weights in a documented adapted
architecture. The MoE study uses observed per-layer assignments only.
Neither constitutes a measurement of a production inference service.

## Experimental map

| Question | Where to find the intervention and its limits |
|---|---|
| Does one developer benchmark suffice? | [Current short sets](QUICK.md), [published grids](PANELS.md), [robustness](ROBUSTNESS.md), [stability](STABILITY.md) |
| Are the same inputs being compared? | [Released and Git code](TRANSPORT.md), [transfer bounds](TRANSFER_CHECK.md), [duplicate arguments](IDENTITY.md), [one-coordinate comparisons](MATCH.md), [matched arguments in I–M](REVIEW_COORDINATES.md), [remeasurement at crossed inputs for all 22 later losses](LATER_GRID.md), [new factor combinations](CROSS.md), [two-factor grids](CROSS_EFFECTS.md) |
| How often is the alarm on the right input? | [Fixed-budget reconstruction and transfer](BUDGET_PORTABILITY.md), [threshold-only decisions at the same rate of unsupported blocks](FRONTIER.md), [reusing historical regression tests](RECURRENCE.md) |
| Which tests are affordable? | [Timing order](ORDER.md), [fresh processes](WORKERS.md), [workloads vs repetitions](REPETITIONS.md), [exposure](EXPOSURE.md), [runtime context](CONTEXT.md) |
| Can we reverse a local decision without sacrificing gains? | [Matched 20-arm analysis](INTERVENTIONS.md), [PR coverage](results/tables/intervention_ledger.csv), [all 160 held inputs](results/tables/intervention_coverage.csv), [effects](results/tables/intervention_effects.csv), [trade-offs](results/tables/intervention_summary.csv) |
| What changes at a shape boundary? | [GroupNorm](GROUP.md), [same inputs in PyTorch and Liger](JOINT.md), [controlled crops and native calls](GUARD.md), [compile-time divisibility](DIVISIBILITY.md), [RMSNorm](TILE.md), [explicit controls](CONTROLS.md) |
| Where do framework paths matter? | [Host guard](HOST.md), [alignment](ALIGNMENT.md), [INT8 vector width](VECTOR.md), [read/write factorial](SPLIT.md), [INT4](INT4.md), [binding](BINDING.md), [shared preparation](APPEND.md) |
| What changes in paged attention? | [Extraction](ATTENTION.md), [Git backend](CACHE.md), [layout](LAYOUT.md), [decode partitions and reductions](DECODE_SPLIT.md), [one-token steps](DECODE_STEPS.md), [same attention under different head geometry](DECODE_HEADS.md), [exact projections](HEAD_EXACT.md), [dtype control](CACHE_DTYPE.md), [matched precision](PRECISION.md), [prefill](PREFILL.md), [long prompts](LONG.md), [predicting at 8K](LONG_TRANSFER.md), [complete requests](REQUEST.md), [predicting request time from a short prefix](REQUEST_COST.md) |
| Does a change depend on values? | [Embedding and probability inputs](DISTRIBUTION.md), [row interactions](INDEX.md), [iterator guard](ITERATION.md), [Top-P](AIR.md), [functional inputs](AIR_TESTS.md), [paired probability perturbation](PIVOT.md) |
| Do real callers reach that code? | [Reduction](REDUCTIONS.md), [correctness cases](FUNCTIONAL.md), [partitions](PARALLEL.md), [VMoBA](VMOBA.md), [router checks](ROUTER_CHECKS.md) |
| How do effects accumulate? | [Matched sites](TRANSFER.md), [eight additional PRs in three code bases](LATER_TRANSFER.md), [same model across inputs](MODEL_PAIRS.md), [whole-PR and workload-specific warnings](DEPLOYMENT_WARNINGS.md), [equal deployment counts](DEPLOYMENT_BUDGET.md), [mixed inference inputs](MIX.md), [decode on additional contexts](MIX_DECODE.md), [probability support](MIX_SUPPORT.md), [deduplicated comparisons](VIEWS.md), [repeated layers](LM.md), [placement](POSITION.md), [signed contrasts](BASELINES.md), [choice](CHOICE.md), [call sites](SITES.md), [timed budgets](SITE_TIME.md), [paired transfer to a new GroupNorm PR](GUARD_POLICY.md), [adopting from stock](STOCK.md), [equal-count rollouts](ROLLOUT.md), [Git deployment prefixes](GN_PREFIX.md) |
| How much survives dispatch? | [AWQ](AWQ.md), [W8A8](W8.md), [NF4](BNB.md), [routing](ROUTING.md), [routed models](ROUTED_MODELS.md), [external traces](TRACE.md) |
| How to assess the sample? | [Input partitions](FOLDS.md), [device replication](DEVICES.md), [later device keys](DEVICE_REVIEW.md), [model and mixture replication](DEVICE_MODEL.md), [programmatic audit](audit.py), [original records](results) |

## Optional A100 reproduction

Full measurement is distinct from the CPU audit. This is a research
workload on a Linux x86-64 A100‑SXM4‑40GB host. The full study used
substantial disk space for the external models and sources, roughly
100 GiB before allowing for temporary files and package caches. The archive
does not redistribute third-party weights, source worktrees or full datasets.
The external asset licenses and access terms apply. Original metadata,
revision identifiers, numerical observations and analysis code are retained.
Some source histories and their CI jobs may change after publication.

Use a separate copy of the shared Git repository with this study present.
The helper preserves the Git HEAD for the logger and copies the current
study files, including untracked edits, without copying the new measurements.
A fresh clone of the Git HEAD alone does not contain uncommitted additions.
The standalone CPU archive works without Git. To run the GPU procedure
from the archive first place its study files in a matching Git working copy.

1. Check the recorded versions in [environment.txt](environment.txt) and
   [prepare.py](prepare.py). The reference uses the NVIDIA 580.105.08 driver,
   CUDA compiler 12.8.93, cuobjdump 12.8.90, Python 3.12.3, PyTorch 2.8.0+cu126
   and Triton 3.4.0. The [PyG overlay](pyg-requirements.txt) is enabled
   only for graph inputs and the isolated O and P processes. Their
   [dispatcher](snap_dispatch.cpp) substitutes a historical CUDA body
   inside those processes for validated, nonnegative repetition counts.
   It does not modify the installed torch package. Keep the toolkit separate from the PyTorch runtime.
   Build tools include CMake, a C++ compiler, Ninja, Git and curl.
2. From the original repository root, edit the private path below. The
   destination named source must not exist. Do not stage a no-checkout
   measurement copy.

~~~bash
export STUDY_RUN="$HOME/merge-reproduction"
mkdir -p "$STUDY_RUN"
python3.12 -m experiments.merge.prepare copy --directory "$STUDY_RUN/source"
cd "$STUDY_RUN/source"
export MERGE_DATA="$STUDY_RUN/data"
export PILOT_DATA="$STUDY_RUN/assets"
python3.12 -m venv "$STUDY_RUN/env"
. "$STUDY_RUN/env/bin/activate"
bash experiments/merge/install.sh
. experiments/merge/env.sh
python -m experiments.merge.prepare check
python -m experiments.merge.prepare sources
python -m experiments.merge.prepare models
python -m experiments.merge.prepare verify-sources
python -m experiments.merge.prepare build
python -m experiments.merge.measure
~~~

   To check the two independent CPU passes over published checkpoint
   coordinates, run these optional commands after model preparation.
   Use fresh output directories. The GPU tests consume the pinned CSVs.

~~~bash
CUDA_VISIBLE_DEVICES='' python -m experiments.merge.checkpoint_layout --output "$STUDY_RUN/offsets"
CUDA_VISIBLE_DEVICES='' python -m experiments.merge.checkpoint_layout --reverse --output "$STUDY_RUN/reversed"
for file in checkpoint_files.csv checkpoint_coordinates.csv
do
    cmp "$STUDY_RUN/offsets/$file" "$STUDY_RUN/reversed/$file"
    cmp "$STUDY_RUN/offsets/$file" "experiments/merge/$file"
done
~~~

3. Inspect the printed job plan. The build helpers and benchmarks execute
   code from the selected upstream projects. Use a dedicated machine. The
   clock wrapper needs permission to set and reset clocks, verifies that
   GPU 0 is free and uses an exclusive file lock. The memory clock request
   was unsupported on this host. Actual memory and SM clocks were recorded
   separately. No hardware performance counters are needed. From the
   prepared copy, the full suite runs sequentially with

~~~bash
bash experiments/merge/locked.sh python -m experiments.merge.measure --run
~~~

Choose groups with **--group** for partial reproduction. Preserve the
printed dependency order. The measurement orchestrator skips complete
files where indicated. Quarantine a truncated file before retrying.
Keep invalid outputs as observations. To recompute the tables for a fresh
recording, run the individual stages with **--publish** in that copy only.
Benchmark-dependent claims, original exclusions, availability and hardware
assumptions are checked in several modules. A new outcome may require a
separate analysis manifest. The archive verifier tests reproducibility of
the archived observations. It does not guarantee identical timings.

For a new run of the CPU forecast after reproducing the **flat** and
**family** stages, use **python -m experiments.merge.address_transfer --new-recording**
in that fresh copy. The archive verifier requires the original cost inputs
and checks the full prediction file retained before the last family run.

The measurement order grew in stages. Study-specific design notes indicate
what was known at the time. Local SHA-256 lists identify script revisions,
not a publicly timestamped preregistration. The [archived files](provenance)
resolve earlier versions of common scripts and measurements. The original
build and adapter exceptions are recorded in [AMENDMENTS.md](AMENDMENTS.md)
and [ALIGNMENT.md](ALIGNMENT.md). The [aggregation note](AGGREGATION.md)
records the isolation of later case studies. Historical pilot measurements are never
substituted for new locked runs.

## Report build

The report scripts use a separate environment. Install the listed packages
and a Playwright Chromium headless shell. The PDF also requires system fonts
Lato and Noto Sans CJK SC. With the archived tables available, run from
the project root

~~~bash
python -m pip install -r analysis/merge/view-requirements.txt
python -m playwright install chromium --only-shell
python analysis/merge/published_figure.py
python analysis/merge/coat_figure.py
python analysis/merge/coverage_figure.py
python analysis/merge/list_figure.py
python analysis/merge/listdoc.py
python analysis/merge/dispatch_figure.py
python analysis/merge/neighborsdoc.py
python analysis/merge/review_flow.py
python analysis/merge/check_flow.py
python analysis/merge/clock_figure.py
python analysis/merge/report.py
python analysis/merge/brief.py
python analysis/merge/digest.py
python analysis/merge/findings.py
python analysis/merge/tile_figure.py
python analysis/merge/control_figure.py
python analysis/merge/nms_figure.py
python analysis/merge/heap_figure.py
python analysis/merge/impact.py
python analysis/merge/check_impact.py --deep
python analysis/merge/explorer.py
python analysis/merge/check_explorer.py
python analysis/merge/check_links.py
python analysis/merge/cases.py
python analysis/merge/cases.py --check
python -m experiments.merge.bundle
~~~

The PDF builder checks page boundaries, links and bookmarks. The browser
check compares user-visible counts and policies with offline tables and
verifies layout and export. Browser versions, fonts and PDF metadata
can affect rendering bytes. The CPU verifier compares numerical tables,
without relying on pixel comparisons or requiring a browser.
