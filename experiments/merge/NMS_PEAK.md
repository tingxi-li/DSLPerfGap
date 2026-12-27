# Do changes in detector latency and allocator peaks agree?

Exploratory check prompted by inspecting the proposal calls for the two
R50 models. Peak collection was planned in [the detector experiment](NMS_MODELS.md).
The comparisons below were designed after seeing those readings and
before running the [cap-only follow-up](NMS_CAP.md). Keep the latter
separate. This adds no change, timing or image to the samples.

For each of the five PRs use all 36 images in each detector and
configuration. Keep the actual RPN and ROI (or single head) calls and
the full replacement only. Repeat for #8925 alone on the next 36 images
at each proposal cap. Ignore synthetic RPN interventions here. For every
setting report a separate result per site and one for the model. Never add
the peaks across calls. Do not use measurements on invalid historical
pairs to conclude that there is or is not a change in peak memory.

As recorded by [the runner](nms_runtime.py), synchronize, read the live
PyTorch CUDA allocation and reset peak accounting immediately before
the call. Synchronize again while keeping its output. Take the difference
between the high-water mark and that starting allocation in bytes.
This excludes already resident weights, inputs, captured references and
live tensors at the start of each separate measurement. It includes
returned tensors, temporaries and workspace visible to this allocator.
It excludes free reserved blocks and system or other allocations that
PyTorch does not track. These are separate calls outside timed regions,
one per arm per image and scope. The result is neither a hardware
counter nor a measure of all device memory required to run a service.

Compare the duplicate parent to the original on each image. A disagreement
on even one image leaves the peak comparison indeterminate. Require the
detector panel's numerical and timing A/A gates for the matched pair.
For a setting with no confirmed-phase invocation switching algorithm or
native code, preserve the inactive status. If eligible and active, report
**identical** only for exactly equal peak counts on every image, **higher**
or **lower** for at least one change with none in the opposite direction,
and **mixed** otherwise. Keep the number of differing images, both medians,
paired differences, their extremes and all per-image records. Show which
full settings have an observable change at any eligible site and which have
a change in their full peak. Latency still uses the original process and
interval rules. These finite comparisons give no bound on the largest
allocation for unseen inputs, nor do they decide the value of a PR whose
motivation may include avoiding out-of-memory failures.
