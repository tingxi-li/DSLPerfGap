# Independent graph pools for the large ResNet deployments

During preflight, before any formal prefix measurements, capturing all
69 alternatives at once exceeded the A100 40 GB capacity at batch 16 and
288 × 288. The attempted capture raised OOM with 34.79 GiB in graph
pools. Separately U-Net could not initialize because a version check
encountered a temporary Liger module. The initial BiT preflight completed
and passed the offline reader. The [preflight records](attempts/gn_prefix)
and [first harness](provenance/gn_before_batches) are retained. No
preflight latency is used for inference. All three preflights will be
run again with this change.

Keep [the schedule and eligibility rules](GN_PREFIX.md) and every planned
contrast. Initialize the model before loading the temporary Liger bindings,
consistent with GUARD. For ResNet **both batch-16 sizes**, place the main
scope, specializations and all cross-source counterparts in a group of
18 graphs. Split the remaining Git prefixes by alternating successive
prefix sizes between two additional groups. Each includes a separately
captured Git parent, its A/A duplicate and stock. Each retains its own
private pools per graph. The groups are measured sequentially in random
order on identical input tensors. Do not reuse allocations across randomly
ordered active graphs. See [PyTorch on memory sharing across captures](https://docs.pytorch.org/docs/2.8/notes/cuda.html#sharing-memory-across-captures).

Every inference and every difference is timed with the corresponding
baseline(s) within the same randomized blocks and group. Each nonbaseline
deployment is measured in exactly one group. Do not concatenate times
across groups or divide a result by a baseline from a different group.
Only the main group includes eager evaluation, the cross-source comparisons
and the factorial controls. For other groups validate graph outputs against
direct calls, stock and both parent captures as in the main group.
Require identical input digests across groups. Verify both comparisons
to the parent through the two denominators and mandatory equality of
the parent copies. Record all group baselines and failures. The additive
forecast retains the common main-group process-0 baseline fixed before
any prefix measurements. Time in different groups may have different
systematic drift. The split is a limitation for comparing nearby prefixes
on the two larger batches. At batch 1, BiT and U-Net retain the full
single-group interleaving. No changes to the workload, effect threshold,
uncertainty bounds, model parameters or sample size.
