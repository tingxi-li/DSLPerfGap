# L. Test grid and analysis contract

Freeze the [source frame](LANES.md), [input ledger](lanes_grid.csv), build
and timer code before the first GPU invocation. Validate the offline parser
on the smoke files and seal it before performance measurements. This
separate forward-only sample checks transfer outside K. The screening rules
did not determine inclusion. No latency measurements inform the menus.

## Workloads

Use the first distinct entry of each developer or proxy menu as a single
anchor. Test the whole menu as a separate gate. Pool neither their outcomes
nor those of controls. Interleave the 16 held queries per change with all
other configurations after running the anchor. The [grid](lanes_design.py)
contains 804 within-change settings including 84 distinct menu settings,
112 billing units for held comparisons and 608 diagnostic settings. Extra
probes cannot change a primary success or failure. Repeat-based addresses
use exactly equal elements at each offset within a draw.

Use the unchanged budget rankings in design.py. Min and max order by
output elements for dense transform and indexing queries, input elements
for histograms and repeat index generation. Width is output columns, slice
width, larger filter dimension, bin count, or mean repeat count as appropriate.
The path strata are pairs of predicted old and new kernel categories.
For index_select a mixed category describes alignment eligibility within
the kernel. A kernel name alone cannot identify the branch taken by a warp.

- Repeat distinguishes thread from warp assignment. Fix the output at
  1,048,576 indices while varying source count, then vary counts at fixed
  input length. Include concentrated, striped and power-law counts.
- Histograms cross the original 100 and 1000 cutoffs and the shared memory
  limit around 12286 FP32 bins, crossed with content. Use the same random
  draw for full and compressed ranges at a given length and bin count.
- Cumsum crosses the 32-element horizontal tile and 32-row vertical tile,
  including both transposes in the developer table.
- Triangular operations cross row padding, element size, in-place use and
  diagonal. Restore an untouched input before each in-place observation.
- Depthwise convolution distinguishes square 1, 3 and 5 specializations
  from the generic path, including rectangles, stride, padding and dilation.
- Gather compares a stride-zero expanded index with a materialized index of
  exactly the same values. Check 16-byte alignment and the independent
  correctness branch from the developer's example.
- Index selection covers 16 vs 17 rows, whole-slice divisibility, input
  address, Int32 vs Int64 indices, precision and index order. Require a full
  number of warps of 4-element packs for all vector candidates. Negative
  controls include FP32, aligned offsets and small index lists. The script
  replica uses the same seed each time. Its draws do not represent different
  user requests.

## Correctness and timing

Sample one input in each process. All three labels, old, duplicate old
and new, use that same input and the same guarded output allocation.
The out buffer is poisoned before every non-in-place invocation. Keep
a copy of both read-only arguments and check them after every stage.
Require exact numerical equality of every output element to independent
reference calculations. Use integer cumulative counts with a NumPy repeat
reference, FP32 bin assignment with CPU integer bincount, signed integer
series with host Int64 prefixes multiplied by row signs, triangle masks,
explicit FP32 shifted products of ternary inputs and filters, and a flat
take or CPU lookup for gather and selection. Integer-valued sums avoid
ambiguous floating-point tolerances. They limit the numerical domain of
this test. Store the hash of the factors for cumsum and of the unexpanded
index and input for lookups. Record frequencies, index strides, actual
output sizes and pointer remainders where applicable.

Check all three outputs before capture, after graph capture and after each
timer by issuing fresh calls from a restored state. A failed case is retained
and cannot establish a performance outcome. Require valid complete panels
and queries for gate analysis. Use the same fixed stack as K, the driver
API outside timing for graph node identities and dimensions, and no
profiling counters. Randomize the two timers. Graph replay is primary.
The direct timer includes host dispatch gaps visible on the stream.
Use 31 randomized paired blocks per timer in each of three fresh processes.
Restore or poison, sweep 256 MiB, then start the event bracket, excluding
both preparatory operations. Charge first-process configuration time from
input preparation through both timers and validation, omitting library
load and compilation. All timing units are microseconds per operation.

## Outcomes

Apply the existing 1.10 geometric speedup and 1.20 worst-case gate with
the first process. Confirm a held slowdown only if both other processes'
95% paired block bootstrap lower limits exceed 1.20. Analogous upper
limits below 1/1.10 confirm a gain. Also test all-process gate admission,
paired absolute lower limits above 2 microseconds, the K duplicate-old
tolerance and a one-sided simultaneous rank bound over 804 × 2 timers × 2
confirmation processes. Repeat full-panel admission with duplicate
occurrences weighted. Report the developer-evidence tiers separately and
keep the proxies labeled. None of the above weights represents service
traffic.

Apply the six policies unchanged to this additional sample. Stop at the
first process-zero alarm and credit a located regression only if this
specific workload is confirmed. Also report the reasons for misses and
the preselected A–F rule for budgets 1, 2, 3 and 5 respectively, minimum,
minimum, minimum and uniform. Do not retune or pool with the existing
I–K evaluation. Secondary comparisons pair single-factor changes across
settings of the same PR. Count PRs separately from affected cases.
