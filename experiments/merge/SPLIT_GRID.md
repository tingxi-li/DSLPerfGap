# D3. Does the remaining decode penalty require grouping work?

A follow-up using the same SGLang [#47410](https://github.com/sgl-project/sglang/pull/47410)
as [D2](REVIEW_FIX.md). After observing session zero of D2, before D3 timings.
The draft cost at batch one fell after the first correction, but the final
version still appeared slower than the parent at batch eight on longer requests.
Test the first-stage loop directly. This neither contributes a new change nor
alters an earlier gate, timing, workload or label.

## Units and data

1. Use all 31 D2 settings. Reuse D2's deterministic inputs, including the
   grouped-query development setting and every uniform MLA batch in both
   modes. Compare the input, intermediate and output digests with D2.
2. Add eight MLA groups, at batch 1, 3, 4 and 8, each with a trio of adjacent
   lengths. Deterministic mode requests one partition for each 256 tokens.
   For centers 8192 and 16384, test center − 1, center and center + 1.
   The first two have exactly 32 (64) partitions. The last adds one.
   Each preceding partition still has exactly 256 tokens when the new
   partition is added. All three round tokens per partition to 256.
   Give each sequence a fixed cache region, the same Q and nested prefixes
   of one random K/V. Keep buffers and pointers fixed, changing only
   metadata and which cache slots are visible. Poison unused workspace
   before validation. Interleave the three lengths within each randomized
   sweep. No data from the trios enters the 31-setting denominator.
3. Use the original generation, BF16 numerical tests and FP32 comparison
   in D2. Check the active partial results as well as the final output.
   Require all interventions to agree exactly with the final implementation,
   including on active partials. Compare each historical endpoint with
   D2 and record disagreement with the parent separately. A failed check
   excludes the entire input group from conclusion. Preflight every case.

## Matched interventions

The two kernel calls remain a single timed graph. Except for the parent
comparison all calls use the final second-stage logic, split count per
request and buffers. Record driver launch grids, cubin digests and static
compiler metadata off the clock. No hardware counters. Compare

- base, fixed and separate repeats of each.
- **flat**. On the final version only, request zero stride in the grouped
  first call. This restores one program per potential partition with no
  dynamic grouping. Compare cap programs with only L programs, where L is
  the number of partitions with data on each request. The two use identical
  compiled device code.
- **loop**. Select the historical positive-stride path with one of 32, 64,
  128, or cap programs per request and head tile. Each program takes its
  index and successive partitions at that stride. Use a dedicated
  cap-stride launch and a matching cap-stride launch trimmed to L programs.
  At cap all active partitions have their own programs. Compare that loop
  with flat at the same two grid widths. Within a pair, removing programs
  with no data never changes active partition assignment. Varying the
  specialized stride can change the compiled device code.
- **runtime**. As a control, replace only the positive loop step by
  tl.num_programs(2) and use the positive branch with a common compile-time
  flag. Use grids with 32, 64, 128 and L programs. Confirm the same
  first-stage cubin for each width. If L exceeds a width then at least one
  program must process multiple active partitions. Compare 32 to 64, 64
  to 128, and 32 to L, separately from the historical kernels. This
  intervention measures a scheduling change at fixed binary and inputs,
  without distinguishing concurrent work, memory access and scheduling.
  The shortened grids use advance knowledge of L and omit its acquisition
  cost. Do not present these as ready-to-merge policies.

## Comparisons

Before timing require an untimed preflight. Use the same A100 clock and
environment as D2 and three separate processes. In each input group,
prepare every arm and length then interleave all of them in 31 seeded
paired blocks. Fill scratch and warm once before each timed chain of
16 calls. Check every last output after the timed calls, the captures
and the inputs. Report an invalid or unstable outcome in full.

* Primary. Among D2 full-call fixed losses, how many reconfirm, and how
  many recover against both old controls by selecting flat? Repeat using
  only D3 labels, including non-loss settings to check costs. Use D2's
  repeated-process loss, gain, recovery and near-parity intervals. Include
  both new copies in the fixed comparison. Reject a duplicate drift when
  its confirmation median ratio exceeds a factor of 1.05 **and** its
  absolute median difference exceeds 0.5 microseconds in a confirmation
  process. Report duplicate alarms and all excluded points.
* Compare both conditional effects of trimming the grid and choosing
  the loop. Compare 32 or 64 with twice as many programs separately on
  the unchanged and runtime loop. Classify effects by whether L exceeds
  the smaller width. Check inactive work for controls as well. Report
  positive and negative differences outside ±2 microseconds when both
  confirming paired intervals clear the same side, and the unthresholded
  estimates. Keep the fixed versus flat contrasts against both copies.
* For trios, use paired within-block increments on each adjacent addition
  and subtract the first increment from the second. Compare the excess
  against flat with the original cap, and directly compare the runtime
  and historical loops at the two neighboring grid widths. Form all
  differences within a sweep, then apply the same paired interval and
  drift rule. This includes controls with a change in active partitions
  but no added active iteration per program at the larger width.
  The last partial still incurs its own reductions and reads a new token.
  A difference in a one-token change alone cannot identify the mechanism.

Use process zero for screening, the median of per-process medians for
display and the envelope of both fresh intervals and duplicate choices
for decisions. These are fixed, related mechanism checks. No population
inference, multiple-PR tally, parameter search, hardware event attribution
or online-serving estimate follows.
