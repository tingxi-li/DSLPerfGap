# Transfer of workload interactions in inference kernels

## Before timing

Study opened after the A100 archive at `81ab879`. The four previous
implementations in [the original assignment study](../merge/MAPPING.md)
are development evidence, including FBGEMM. All eleven historical changes
in this new study were unseen in our timings. The decisions below precede
new measurements. This is a local, versioned protocol. Authors' descriptions,
performance claims, code, tests and prior mechanisms are visible. It is a
test of predictions on new code, without a blind claim of mechanism discovery.

The unit is an upstream change. A schedule, pair, process, shape or
implementation variant never adds a change. We keep the primary 125 and
the original 18 positives frozen. Do not count this purposive sample in
either denominator. A negative prediction, no endpoint reversal, a build
failure and an invalid or unresolved comparison all survive in the ledger.
After the listed changes and controls, stop. Retire the other paused jobs.

[Search leads](search.csv) record the routes into the [code screen](screen.csv).
We used GitHub PR searches for row, thread, warp and block assignments,
available project histories and the prior study to find informative
before/after code. Search rank is recorded for provenance. The 22 inspected
changes are a purposeful short list. The shortlist and queries provide
no complete sampling frame. Use first-parent Git comparisons for landed
code. Our fixed stack rebuilds the operator, sometimes a selected path or
an individual stage, in a common binding. It does not replicate a checkout
of each entire application, original compiler flags or authors' devices.

## Opportunity cost of assigning one warp to a row

The input has m independent rows of L units. In five implementations
the parent packs multiple rows in a warp, with one thread per row.
The new path can devote all 32 lanes to a row. The unit is a softmax
element (FERRUM), an innermost sum element (Luminal), a 32-value Q8_0
group (Locus), a CSR nonzero (scx) or a pooling-window element (llama.cpp).
Choose a contiguous dynamic last extent for Luminal. Upstream known
literal extents use a separate width heuristic. scx and llama.cpp keep
the parent mapping on short rows. In the expert-gate control (GoAI)
the parent already reserves a full warp per row with one active thread.
Use its top-1 renormalized path. This change tests specificity and
does not enter the five implementation tests.

**Hold m at 131,072. Use A with L = 32 and B with L = 1**, as in the
original study. In a paired timing block define r as time after divided
by time before. I = r(B) / r(A). Anticipate that a short row has a high
opportunity cost when the alternative packed distinct rows.

1. For each of the three unguarded changes predict a gain at A, a
   loss at B and I above 1.20. Evaluate the three parts separately
   and the conjunction. For the two guarded changes predict a gain
   at A, B within [1/1.10, 1.10] and I above 1.20. Require that removing
   the guard at B yields a loss relative to the parent and to the landing.
   The forced branch is a diagnostic. For all five also test gain, loss
   and I for the always-wide path. For GoAI predict B excludes a >20%
   loss, since the parent already paid for the warp. A contrary observation
   would show that this reasoning omits another cost. Do not select
   widths based on these results.
2. For each of the five, use its own device loop and reduction or staging,
   varying assignment in a single binary with 512 blocks of 256 threads.
   Slot s reserves s neighboring lanes per row. Width w lets at most w
   of those lanes process units. Compare w1, w4, w32 (s=w) and p1, p4
   (s=32, w=1 or 4). Keep row count, addresses, output and reduction
   rule at a given width fixed between packed and padded versions.
   Lane addresses, coalescing, available issue slots and loop count per
   thread can change. Record the limitations for each implementation.
   Compare the full schedule, not just the arithmetic body of a shuffle.
3. In separate probes predict all 512 blocks work on both primary inputs,
   and the fraction of threads entering the unit body at B is 1, 1/4
   and 1/32 for w1, w4 and w32, respectively. For p4 it is 1/32 at B
   and 4/32 at A. The w32 fraction at A must be 1. In Q8_0 count
   dot-product groups, not cooperative word loads.
4. **Original prediction L.** Require w32/w1 at B > 1.20, w4/w32 at
   B < 1/1.10, I of w32/w1 > 1.20, and Q = (w4/w32 at B)/(w4/w32 at A)
   < 1/1.10. **Additional specificity test.** At B predict w4/p4 and
   w1/p1 each below 1/1.10. With w4/p4, the work and reduction sequence
   per row agree, distinguishing packing from the change in reduction
   width. Report p4/w32 as well, including improvement due to fewer
   stages even with no packing. Predict B loses more than A to width
   changes, not that matching the number of lanes is the only factor.
5. In [the fixed pairs](pairs.csv) also keep payload fixed (four million
   one-unit rows versus 131,072 rows of 32), double m, use an interior
   64 to 4 pair, move inside each short-row threshold and change m
   alone. Report equal-work and interior outcomes alongside the primary
   pair. As specificity checks predict that doubling m at fixed L=1
   or 32 has a smaller interaction in absolute log units for the
   w32/w1 contrast than the primary length change. The smaller m=4096
   is exploratory. A packed width of one may itself underfill the grid.

## Opportunity to use more SMs

The other five changes split a logical task across multiple blocks.
The payloads are different. Only within-change contrasts are meaningful.
Hold **eight partitions per row** fixed at A with 512 independent tasks
and B with 16. One block per task leaves at most 16 SMs with work at B.
Eight blocks per task permit 128 useful blocks. At A even one block
per task can already visit every SM. We expect increasing the split to
help B more than A. We predict an improvement at B separately to prevent
a slowdown at A from counting as a rescue.

* FlashInfer uses SiLU times a second vector on BF16, 2,048 outputs per
  256-thread chunk. SGLang uses the BF16 TileLang mHC post-mix with four
  channels and 1,024 hidden values per chunk. ORT uses FP32 last-axis
  ArgMax and 1,024 elements per scanning step for the cooperative block.
* Tona uses its state-only DeltaNet forward replay, head width 128,
  one token, 16 state rows per chunk, with independent V heads.
  Foundry uses the rank-select stage of the optional large-k path
  with 2,048 candidates, 256 per chunk, k=257. Report this last stage
  separately from full top-k. Its candidate comparison count stays fixed
  at fixed input, with replicated candidate loads as the grid grows.
* For all five historical changes including optional paths predict I
  below 1/1.20 and a gain at B. At A expect near parity for FlashInfer,
  SGLang and Tona (one block per row retained). For ORT the parent was
  serial, so predict a gain at A too. Foundry may lose occupancy to
  repeated list reads at A. No endpoint prediction there. Do not
  infer an actual gain-to-loss reversal without both confirmed endpoints.
* At fixed input take the split-capable device loop from the landing.
  Compare effective splits of 1, 2, 4 and 8 (y1 through y8). An idle1
  sham launches the same grid as y8 with only one productive block per
  task. Use a common runtime-parameterized binary per shape where legal.
  Record all exceptions, initializations, scratch and any separate passes.
  Test whether the target moved by counting productive blocks and distinct
  SM IDs in off-clock instrumented executions. At B require 16 working
  blocks with y1 and idle1, 128 with y8, and at least a doubling of SMs
  visited for y8 relative to each control. At A require both y1 and y8
  visit at least 90% of the 108 SMs.
* **Prediction G.** Require y8/y1 and y8/idle1 below 1/1.10 at B and
  Q = (y8/y1 at B)/(y8/y1 at A) below 1/1.10. Report idle1/y1 separately.
  As a specificity check predict a smaller absolute log interaction
  between 1,024 and 512 tasks (both grids large) than between 512 and 16.
  Also show all intermediate m and split choices. Do not claim that SM
  counts in separate executions measure simultaneous occupancy.
* As a more literal transfer of the earlier fixed-work experiment, use
  the three implementations whose split loops admit 32 nonempty chunks
  and long rows. Repeat the 2 versus 32 split and idle2 sham at
  A=(256,32), B=(4,2048) with equal primary payload, and A=(256,128),
  B=(4,128) with fixed loop length. Use the G inequalities on these
  pairs with 8 and 128 productive blocks at B. These include deliberately
  extreme stress shapes. Do not use them to replace the 512 versus 16 result.

## Measurement and inference

Use the A100 environment of the earlier study, fixed compiler, SM lock
1,215 MHz and observed memory clock 1,215 MHz. No hardware counters.
Check launch nodes, buffers and numerical results outside timing. Use
finite exactly representable values for integer, index and dyadic
reduction references. For float math use FP64 or FP32 references,
record pointwise and relative error, require relative L2 at most 1e-4
in FP32 (for BF16 at most 0.01) and separately check identical discrete
decisions. Keep the same rows within each arm comparison. Reset mutable
state before each timed replay outside events. Include required workspace
initialization in the captured operator. Preflight with a different seed.
Keep failed attempts with corrections. Do not change a timing threshold
or replace a failing change. Omit any invalid configurations from effects
and include them in the coverage table.

Use three fresh processes each, 31 blocks of randomized paired calls
per preparation per process. Run 0 screens. Require both confirmation
processes, and both separately captured parents for native effects. Use
one CUDA graph replay following a write to an unrelated 256 MiB buffer
as primary. Repeat after immediate reuse as a sensitivity. When the
operator mutates inputs, re-arm from a copy outside events and report
the difference in preparation. Require paired duplicate-parent median
within [1/1.05,1.05] or absolute median drift under 2 µs per endpoint.
Report the mean of two confirmation medians, averaged across references
where applicable. Compute ratios, increments, log-magnitude contrasts
and interactions inside each block before taking medians.

For decisions use simultaneous order statistics 3 and 29 of 31 in
each process with at most 200,000 one-sided tails across declared
effects. Count tails in the final audit. Treat the two directions, absolute
and relative metrics, preparations, processes and references separately.
This is conditional on independent signs within each process. Also
check 10/22 and the earlier nominal 11/21 ranks. Count a gain if the
upper bound is strictly below 1/1.10, a loss if the lower is strictly
above 1.20, and parity if inside [1/1.10,1.10]. For predictions use
support when the whole envelope passes, refutation when entirely on
the failing side, otherwise unresolved. Any unverified intervention,
unstable baseline or failed reference is uninformative. Keep secondary
checks separate, including a requirement of over 2 µs absolute change.

Report per-PR outcomes, counts by family and worst leave-one-repository
counts. Also remove all repositories of the main 174 and earlier
four assignment cases at once. Avoid inference from the number of
inputs as independent confirmations. Distinguish an effect in a
controlled loop, the native contrast and an actual native reversal.
This design tests conditional transfer on selected code. It cannot
identify a frequency of causes across all upstream optimizations or
promise the same limits on a different GPU.
