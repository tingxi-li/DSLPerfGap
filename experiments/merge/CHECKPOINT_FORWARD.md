# K2e. Does the observed checkpoint order change a GPU forward?

Follow-up to [K2d](CHECKPOINT_LAYOUT.md), designed after inspecting the
offsets and some K2b/K2c measurements. Use every inspected checkpoint
with a valid FP32 interpretation of the aligned payload where **every**
eligible module's predicate differs from registration packing. Five
models satisfy this condition, including both directions and one model
with a single targeted call. Include all of them. This is conditional
mechanism evidence on one change, not an unbiased held-out sample.

## Intervention

One FP32 image per forward. Same pretrained weights, seven requests in
each of three processes and held-out decision rule as in
[K2c](FAMILY.md). Do not time model construction or layout changes.
Check all involved byte ranges, numeric values and effective CUDA
addresses. Copy the complete safetensors data buffer, starting immediately
after its header, to a single aligned byte array on the device. Construct
typed views only for naturally aligned FP32 arrays. Independently flatten
in parameter registration order as in K2c. Keep both sets and all native
parameters live. Only rebind the selected LayerNorm scale and bias vectors
to each respective set. All other parameters use their original device
pointers throughout. This isolates the role of those addresses from
reordering all the remaining weights. This is an intervention that uses
the physical offsets of a published file. No application or loader is
assumed to retain these offsets on device.

For each storage choice capture four full-forward CUDA graphs with
the historical ATen binding. Compare old, duplicate old, new and a
selective policy using the old implementation where scale or bias would
break the four-element alignment condition, otherwise new. Use unchanged
model inputs, check invocation order, strides, addresses, activation
alignment after contiguity and graph node counts. Track all changes of
other graph nodes. Require each capture replay to equal its direct call
both before and after timing. Check each result against old on the same
layout, the corresponding stock forward and native stock using the K2c
tolerance. Record exactness, tighter checks and predicted classes.
Keep any invalid settings. Use all arms for the paired validity gate.

## Timing and assessment

One untimed first-image preflight on every model. Three fresh processes,
one per run, each in a random model order. Interleave all eight graphs
for 21 paired blocks per request in new randomized orders. Use CUDA
events, with no scratch preparation between full forwards. Require both
layouts' duplicate medians to stay within the 1% drift threshold on
both confirmation runs. As in K2c, for each request take the median over
blocks, then take median and exact empirical 95% percentile limits over
the seven requests per process. Report means of the two confirming
medians and envelopes of the two intervals. Apply the 1% effect rule
to simple ratios, zero to excess microseconds.

Subtract new minus old on the registration layout from new minus old
on the checkpoint layout, always paired within a block. Expect a larger
time difference on the layout with more vectorization losses. Test the
analogous duplicate-old and selective differences. Retain negative,
unresolved, invalid and unstable results. The absolute latency of a
forward includes work unaffected by LayerNorm. No inference on user
populations, new architectures, training or compiler versions.
