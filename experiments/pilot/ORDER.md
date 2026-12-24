# Is the development point special?

This sensitivity check was defined after the primary results. Retain the
six measurements per PR and the original preferred comparator. Recompute
admissions and independent confirmations for each possible development
workload, setting it aside from the regression test. Include the smallest,
the largest and the first listed workload. Use stable ascending workload
scale, with manifest order breaking ties and the originally selected
largest-scale point ranked last. Measurements are reused. They describe a
rotation of the label at a fixed execution order and are not independent PRs
or evidence for executing the inputs in a different order.

Rotating the development point identified AWQ dequantization in vLLM PR 7386
as an additional lead. Its largest shape was measured first. Since
torch.compile may specialize the first input and generalize after seeing
another shape, measure both actual orders on the A100. Fix packed weight
rows at 3584, group size at 128. Vary only the packed column count in the
first two calls, 4736 then 576 or 576 then 4736. Use 448 as the same third
case. Compare default torch.compile, dynamic=False, and dynamic=True.
Each (mode, order) has its own process and fresh disk cache directories
and runs on exactly the same inputs for each shape. Randomize the order
of these six processes in each of three rounds. Use the unchanged operator
runner with eager checks, the same 21 timed pairs and correctness tests.
Log per-call compilation activity in addition to time. Apply the original
development and confirmation gates to the first and second workloads.
Check whether relative performance follows input shape, execution order,
or specialization mode. No revised primary labels or sample counts.
