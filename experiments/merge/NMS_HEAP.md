# Does a one-box NMS transition follow the CPU allocation boundary?

Exploratory mechanism test. The ordinary NMS study and the #1704
RetinaNet measurements suggested a sharp change between about 15,500
and 17,300 boxes. A separate CPU-only allocation probe suggested
different behavior around 32 MiB. This design was fixed before timing
any of the GPU controls below. Keep this analysis separate from the PR
sample and from real-image deployments.

The historical parents of [#1704](https://github.com/pytorch/vision/pull/1704)
and [#8766](https://github.com/pytorch/vision/pull/8766) both transfer a
mask to CPU. #1704 changes mask generation. #8766 moves the dependent
scan to the GPU. The mask for N boxes has N × ceil(N/64) 64-bit words.
At N=16,384 this reaches exactly 32 MiB. Changing 16,383 to 16,384
does not add a column or change the 256 by 256 mask grid. The next box
adds a column. Is it the size of the host allocation that governs a
sudden increase in time? Can the historical PR reverse direction?

## Intervention

Use the same historical libraries as [NMS.md](NMS.md) and run ordinary
FP32 NMS with IoU .7. At each of 16,320, 16,384 and 16,448 compare
the input at that count with the input **one box shorter**. Also include
16,385. Use disjoint boxes with unique declining scores. At the central
pair also use fully coincident boxes. Lower N is a prefix of higher N.
Every box survives in the disjoint case. Only the first survives in
the coincident case. Check exact indices against both the analytical
answer and the installed version before and after. The disjoint case
is of interest because the new scan still has to consider all boxes.
Hold the software, clocks, geometry and data fixed across processes.

Use the environment of a fresh process to leave the host allocator
alone or set one of three static thresholds. For each K in the three
counts above, use the midpoint in bytes between the masks at K−1 and K.
Hold the trim threshold at 128 MiB in the three intervention processes.
Use the [GNU C library allocator tunables](https://sourceware.org/glibc/manual/latest/html_node/Malloc-Tunable-Parameters.html)
only for that child. At the start of each controlled case request release
of unused heap space. Do not do that for the native condition. Compare
causal effects between the three static conditions. Keep native as a
separate reference because default allocation can depend on process
history. A threshold does not guarantee a new mapping if the allocator
already has suitable space. Check the observed behavior.

Collect two additional diagnostics on each case.

- Measure the same-sized contiguous CUDA tensor copied to a fresh CPU
  tensor and to a preallocated, already touched CPU tensor. The payload
  is deterministic and constant. Require exact bytes. This control has no
  NMS computation. The resident tensor remains live in the control timing,
  outside the historical PR measurements.
- On separate, untimed calls log changes in glibc's mapped allocation
  counts and bytes while the returned object is alive, and process minor
  page faults before and after invocation. For NMS an intermediate may
  already be freed by return. These OS measurements include surrounding
  runtime work and cannot locate an individual fault. Never claim each
  page is a distinct GPU access. No hardware counters or tracing inside
  timed blocks.

## Timing and conclusions

First run a preflight on the middle threshold. Three rounds use four
fresh processes each with permuted allocator order. Randomize workloads
in each process, match workload order within round, randomize arms in
each block. Time 23 synchronized wall-clock blocks after three warmups.
The six historical arms include two copies of each parent. The transfer
comparison has two fresh copies and one reuse. Each diagnostic runs
once before and once after the timing. Do not remeasure based on results.

For each of 4 modes × 9 inputs × 3 comparisons require exact checks in all
three processes. Use round zero as screen. In each of rounds one and two
require the median duplicate ratio within factor 1.05 or a paired absolute
difference of less than 2 µs. Use two-sided 95% median order intervals
for new time divided by each parent. For a loss require all lower bounds
above 1.20. For a gain require all upper bounds below 1/1.10. Keep other
outcomes. A conservative check uses a Bonferroni factor of 108 × 2 parent
denominators × 2 confirmation processes × 2 tails. Median time and ratio
point estimates average the two confirmation medians. Confirm a flip
only from two resolved, opposite endpoints. Record any such pairs
among the three one-box pairs and the central plus-one control, and
compare at fixed N across static policies. Distinguish shifts in an old
arm from slowdowns of a new one. Localize timing changes using page
faults and transfers, without extrapolating to other drivers, hosts or
allocators or inferring that any particular model would see the same jump.
