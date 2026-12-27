# Scope check with the native and alternative penalties

Extension of [SHIFT](SHIFT.md) on the two implicated Paddle PRs #30217
and #31821. Fix before running either the local interventions or the
full-model timings. The local and model inputs use different images.
Every model in shift_sites.csv participates. Use FP16 batch one. This
experiment isolates a historical kernel pair in the same external
architecture, not a comparison of framework releases.

In each of three processes evaluate nine new image IDs per model, common
to all eight models and both PRs. Use the first process as screen, the
two other disjoint sets as confirmations. Reuse the published weights,
preprocessing and external model code, including all window shifts,
projection weights and residual paths. Substitute the corresponding
prebuilt historical full Softmax routine at every actual dense Softmax
call. No attention decomposition. Instrument captures and compare
kernel node multisets. Subtract the measured isolated targets from each
full execution graph and require invariant non-target nodes. Inputs to
the historical calls remain contiguous.

Use the historical parent at every site as the common baseline. Include
a recapture of it for A/A. Replace just the sites with a real shift
mask, just the complementary sites, or all sites. Use each model's
actual stored -100 penalty as the reference condition. For a second
condition change each stored -100 to -64 in place in that same graph.
Feed the selected image and update penalty buffers outside the timed
events. No updating or selecting a recall policy in the graph. Preserve
the order within a pair and randomly permute the ten arms per block.
Use 21 blocks per image. A direct forward of the unmodified
network provides a numerical context and does not supply the denominator.
Record fallback-free kernel identities and the number of calls.
The alternative penalty is an intervention for these models and sampled
inputs. It is not a recommended global change in masking semantics.

Require finite predictions, correct guard and replay checks, exact
agreement of parent and its duplicate, relative L2 at most 0.005 against
the corresponding all-parent pipeline and identical top-1 per image.
Measure and report separately how this differs from the unmodified
model. Keep the alternative penalty separate if it changes outputs.
For claims about the same answer require exact logits for each arm
across both penalty values, in every process. Invalid target comparisons
are retained with no performance conclusion. Check the isolated functions
under [the previous protocol](FRAMEWORK_EXEC.md) as part of SHIFT. No
quality, training or model accuracy inference.

Use the nine-image ranks 2 and 8 of [BIAS](BIAS.md). For an intervention
relative to parent use both historical parent captures in both held
processes. Require duplicate-parent medians strictly within ±1% and
both processes' bounds beyond the ±1% practical boundary in the same
direction. The primary endpoint is whole-network replacement at -100.
Keep unconfirmed effects and all numerical outcomes visible. For each
scope also measure the relative change of the PR effect from 64 to 100,
as the ratio of the within-block ratios at the two penalties with both
parent denominators. Retain cumulative cost and complement at both
penalties. Compare held-out absolute changes with sums of the matching
screen-process isolated differences, for every site and using the first
occurrence of a shape or separately the first occurrence for both mask
roles. These are shadow estimates. Do not count network conditions as
distinct contributions to the historical PR sample.
