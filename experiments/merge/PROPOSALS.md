# From the historical TopK change to proposal selection

This is a pre-specified implementation transfer of [PyTorch #60314](https://github.com/pytorch/pytorch/pull/60314)
within the retrospective [TopK case](BOUNDS.md). We know the field report
and have run shape-only correctness preflights. No timings from that
experiment or this detector replacement were used for the design.
Do not count the models, calls or the inverse edit as new changes. The
historical workload source is unknown. These are independent, real uses
of the operation at inference, with no claim that they caused the report.

## Scope

Take all three two-stage detectors from [the separate NMS experiment](NMS_MODELS.md).
Use the same Torchvision 0.23 COCO_V1 weights, eval transforms, 36 images
and three preflight images, one reserved per process number. The earlier
experiment used the same inputs with a different code change. Keep an
entire image resident on device, batch one, and include the normal resizing
inside the detector. Keep default confidence, output limit, NMS and other
settings. Vary only the maximum number of candidates selected per pyramid
level before NMS. Use the model default (1000, 150 or 1000), the historical
benchmark k=32 and the later report's k=2000. Where k exceeds the level
width use the unmodified detector's minimum rule. Results apply within a
setting only. The settings can have different prediction quality.

Cross FP32 and autocast FP16, keep the original weights, and record actual
TopK precision. Use three separate processes per detector and precision
with the frozen disjoint sets of twelve images. Randomize setting and
image order within each process. Preflight using each separate reserved
image and all models and settings. Fix the local toolchain for all arms.
Check the Torchvision version, proposal code digest and actual site
inventory. No other operator, including NMS, changes.

## Replacement and output contract

Run the original [proposal selector](https://github.com/pytorch/vision/blob/824e8c8726b65fd9d5abdc9702f81c2b0c4c0dc8/torchvision/models/detection/rpn.py#L231-L241).
It uses Tensor.topk for each level, shifts the returned indices and
concatenates them. Interpose on this method only. Verify that every
invocation matches the recorded per-level width, counts, dtype, layout
and k. Record scores, shape, strides and pointer remainder. The final
slice can have a nonzero offset. Preserve the original contiguous views,
including natural element alignment, when passing them to the C ABI.
The scalar selection code permits this. Returned scores and indices are
freshly allocated in each forward. Python and C ABI overhead is shared
by all historical arms. A current native control supplies context only.

Use the 1024 parent, its duplicate, the 512 merge and the parent binary
with a 512 runtime cap. Also change only the first level or every level
except the first. Keep native scores, indices and final predictions as
an external check. Require exact sorted scores against a full sort,
in-range distinct indices, correct lookup and untouched guards on the
isolated calls. Report boundary ties, index agreement, and whether the
proposal indices and downstream predictions agree, including detection
counts, labels, confidences, coordinates and masks where present. Never
repair ties by postprocessing. Check full results and inputs on each arm
before and after timing. Check the actual count of patched calls. Preserve
any output differences separately. A strict deployment comparison needs
identical final predictions and identical selected indices to the parent,
including the duplicate. Report agreement with current native separately.
A missing, invalid or ambiguous comparison cannot count as harmless.

## Matched timing

For every image record three scopes, each with its own denominators.

1. Measure one isolated call per level on the original scores, sorted
   as in deployment. Use 31 matched blocks of four historical arms after
   a 256 MiB write and after an identical prior replay. Record kernel
   identities against compiler outputs, grid, block and guard checks.
2. Replay the entire per-level index selection, including offset and
   concatenation, once following the cache write and once following
   another replay. Use 31 randomized blocks and all seven arms. Check
   each graph against its direct output and verify launch counts of
   the historical kernels. Include no filtering or NMS here.
3. Measure full eager synchronized latency to detector outputs. Use
   eleven interleaved blocks after two warmups. The host patch stays
   installed for all timed calls. Put reference checks outside the
   timing window. Use matched-image denominators. Include weight
   transforms from device tensor to final detections inside the model,
   with host input decoding and transfer excluded. Report arm-specific
   timings, including native, without presenting the wrapper as the
   installed PyTorch binary.

Use paired block medians first, then the unweighted median across twelve
images per process. Use two-sided 95% distribution-free order bounds on
images (ranks 3 and 10), conditional on the device. Use process zero
as a screen. Confirm only if both remaining processes and both 1024
denominators clear the margin. Require median A/A within a factor of
1.05 or 2 microseconds for local/selector and strictly within one percent
for the full model. A local or selector loss needs lower bound above
1.20, gain needs upper bound below 1/1.10. Require both bounds within
the corresponding interval for a bounded decision. Use symmetric
one percent as the primary detector margin and repeat with two and
five percent. Report unstable, inconclusive and invalid comparisons.
Consider the 512 vs cap-only comparison against its single denominator
as an additional mechanism diagnostic. Preserve the original orientations.
Summarize point effects by the mean of the two confirmation medians.
Use the same process numbers and image IDs for any comparison across
scopes. A sum of isolated times or of the two partial replacements is
descriptive only. Do not perform independent-proportion inference across
correlated images, levels or settings. Report changes relative to native
separately from the historical comparisons.
