# From a public NMS benchmark to real detection calls

Design recorded after reading the history and constructing the checkpoints
on CPU, before GPU NMS timings or running the detectors. This is a paired
case study in a new deployment family closely related to the proposals
in [NMS.md](NMS.md). Its five changes share code and history. Preserve
the original 174 changes and the two earlier model panels separately.

## Sample and workloads

Use all seven specified Torchvision 0.23 COCO_V1 detector checkpoints in
[nms_assets.py](nms_assets.py). Three two-stage models (Faster R-CNN R50 v2,
Faster R-CNN mobile 320, Mask R-CNN R50 v2) call batched NMS once in the
proposal network and once in the box head. RetinaNet R50 v2, FCOS R50,
SSD300 VGG16 and SSDLite320 mobile have one such postprocessing site.
Check execution and actual invocation counts. The first proposal call
separates feature levels, while the classification heads separate object
labels. Do not treat the two label meanings as interchangeable.

Use a deterministic sample from the 4,952 distinct annotated 2017
validation images in the two pinned Parquet shards of
[detection-datasets/coco](https://huggingface.co/datasets/detection-datasets/coco/tree/cf0b22332314a937e9dc8a1957b21725430bb41d/data).
Order by SHA-256 of the UTF-8 string "merge-vision-01:" and decimal image
ID concatenated, smallest first. Set aside the first three images only
for preflight. Assign twelve distinct images to each process in rotation
from the next 36. The same 36 occur in every model and condition. Keep
image IDs, dimensions, rows and digests, never distribute the images or
weights. Check the [image](nms_images.csv) and [weight](nms_assets.csv)
manifests before execution. There is no selection for retained object
count, class count, confidence or speed.

Batch one image. Apply the weight transform to an RGB image, then use its
FP32 tensor on the GPU. For each detector use three configurations.

1. **Default.** Unmodified evaluation parameters.
2. **Low.** Change only the final detection score threshold to the smaller
   of .001 and one tenth its usual value (.0001 for SSDLite).
3. **Limit.** Keep that lower threshold and change one candidate limit.
   Use 4,000 pre-NMS candidates per RPN level in the two-stage detectors,
   4,000 per level for RetinaNet and FCOS, and 100 per label in SSD and
   SSDLite (originally 400 and 300 per label). Preserve post-NMS caps,
   RPN score and all IoU thresholds and transforms. This is a sensitivity
   test, not a claim about users' default choices or equal detector quality
   when changing these parameters.

## Interventions and measurements

Use the five historical pairs of batched NMS, including the actual
unchanged legacy Python wrapper of #1704. Compare parent to landed on
identical tensors, with one duplicate of each parent. Also use the 25k
cutoff with #8766's old native kernel, closing the 2×2 control for the
final two changes. On two-stage architectures measure each PR applied
only to the first site, only to the second and to both. The old arm
retains the PR parent everywhere. Use the released detector as a separate
control. Replace the operation at the eager Python call, leaving the
rest of the installed network and weights fixed. These experiments
transport historical operators into contemporary models and are not
measurements from the original software releases.

For each image, collect stock calls and check each localized historical
implementation on each captured tensor tuple. Log counts, distributions,
ties, ordering, branch decisions, native call sizes and exact output.
For the full forward record inputs and returned indices at every site
and all final outputs on separate passes before and after timing.
Require exact match to stock inputs, retained indices in order and all
final tensors, including masks. Require both parent arms and the
candidate to pass for every relevant request. This protects the timing
comparison even when a changed intermediate order might be hidden by
a final top-k operation. Tabulate failed pairs and those with identical
final outputs separately. Do not treat the latter as confirmed NMS
comparisons. Distinguish score ties, different index sets and differences
only in ordering without attributing every discrepancy to a tie. Exact
stock agreement on this sample does not establish general correctness.

Time the uninstrumented localized functions and the entire inference
forward in separate randomized, matched blocks on the locked A100.
Use 17 measured blocks locally and 11 in the model per image, after
three and two warmups per arm respectively. Randomize arm order in every
block, and shuffle requests and configurations within each model and
process. Use the same synchronized wall clock as NMS.md to include the
CPU portion. One prebound callback chooses the full model implementation
by site in every timed arm, with no data checks or tracing in the timed
region. Check invocation counts outside it. The stock control uses the
same callback. This includes model-side resizing, backbone, detection
heads, postprocessing and native CPU transfers, excluding image decoding,
checkpoint loading, GPU upload, output validation, disk I/O and queuing.
Measure timing with autograd off and identical software for every pair.
Take separate peak allocation measurements. No training or counter data.

## Analysis fixed before preflight

Unit of an inference result is a PR, detector and configuration, not a
single region, a per-image invocation or a block. There are 105 all-site
settings. Compare default settings separately from the two stress
conditions. For threshold changes, show path activation rates, including
settings with no switches. If no call in either confirmation changes
algorithm, retain the observation as an inactive control. A gain from a
comparison of forced alternatives cannot change that status.

* Reduce paired ratios and differences to one median per image. Use
  process 0 for screening only. Each of processes 1 and 2 has twelve new
  images. Within each, take medians over images with the two-sided 95%
  order interval (3rd and 10th order statistics for twelve). Show the
  mean of the two confirmation medians and the envelope across
  confirmations and old denominators. Intervals describe the specified
  samples under independent-request assumptions. Use no population
  inference over PRs and no counts across the intentional image reuse.
* In both confirmation processes require median duplicate drift strictly
  below 1% in the model. Locally require the ratio within factor 1.05 or
  an absolute discrepancy below 2 microseconds. Retain invalid, unstable,
  inactive, unresolved, bounded, slower and faster outcomes. Require
  agreement of intervals under both parents on each confirmation. Use
  ±1% full forward, repeat at ±2%. Use >1.20 or ≤1/1.10 locally.
  Separately show a conservative paired order sensitivity pooling the 24
  confirmation images, adjusted across 105 all-site settings, both
  directions and both parents. Keep the separate-process rule as well.
* At two sites measure the extra contribution of adding the second
  replacement to the first over total old time within the same block.
  Report the factorial interaction (both − first − second + old) divided
  by old, using both old denominators. Compare additive estimates from
  both isolated invocations to multiplying the first by two. Retain
  observations with no meaningful cost or gain as well as reversals.

## Small testing budgets on unseen images

Evaluate a separate question from the primary RQ1 detection study. Can
two or four isolated calls on images in process 0 anticipate which
full replacements will cost >1% on the 24 unseen images? No rule can see
confirmation inputs, correctness or times when selecting sites. The
stock traces in process 0 and median old full-forward latency are common
side information. Count each selected captured site as a query. Estimate
fractional cost as mean selected paired microsecond difference times
number of sites divided by the process-0 median old full-forward time.
Trigger above 1%. Compare absolute percentage-point errors, warnings
on confirmed slower cases and on bounded or faster cases. Report
inactive, failed, unstable and unresolved outcomes without calling them
safe. Require usable process-0 times and checks for **all** candidate
sites to compare policies on the same pool. A full old trace has cost,
and varying per-query times make equal counts different from equal
wall time. This diagnostic evaluates the pricing assumption, not a CI
recommendation.

* Uniform unordered subsets without replacement, exact expectations.
* Alternate the fewest and most boxes over all calls. With ties sort by
  image slot and call order.
* Prefer smallest absolute distance to an old or new dispatch cutoff,
  using the number of boxes. For #1704 take the nearest 64-wide boundary.
  For #8766 use the common 5k cutoff. Break ties by slot and call.
* Cover observed pairs of old/new paths, taking the first remaining
  request in each group in descending frequency order, then round-robin.
* Allocate evenly to invocation positions. Sort within positions on box
  count and choose central order quantiles (floor of (j+0.5)×n/k for
  zero-based rank j and k allotted queries).
* As a reference only, report all process-0 calls. Also price screening
  from observed local times of old, duplicate and new, excluding tracing,
  common setup and checks.

Keep per-change and per-configuration results. These correlated choices
on one history do not prove a new method or add independent PRs.

For clipped proposals also report counts of nonpositive extents from the
stock trace. Keep comparisons with exact outputs on detector-emitted
tensors and tabulate the subset satisfying the documented box coordinates
throughout. Do not generalize a speed or correctness claim about arbitrary
boxes from clipped out-of-contract examples. The full inference output
comparison uses exact tensor equality, including shape and dtype.

Each confirmation median must itself be on the correct side under both
denominators for the conservative pooled sensitivity. The pooled order
bound supplements, and never replaces, the two-process interval criterion.
The testing policies use only PR parent versus landed for the time estimate.
For ties in the order of equally frequent path pairs, use the earliest slot
and invocation. An additive forecast is a descriptive approximation as the
timers synchronize and CPU work can overlap with GPU work in the model.
