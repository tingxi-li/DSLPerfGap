# A single sensitivity check across all primary timing comparisons

An exploratory offline check proposed after measuring A–M and reviewing
the primary 18 PRs and their absolute margins. No new benchmarks. This
supplements the original per-input confidence intervals and the narrower
family checks. It makes no adjustment for the choice of projects,
protocols, operators, timings, ablations, subsequent tests or paper examples.

* For coverage use all planned nondevelopment inputs of A–F, including
  invalid tests and both frames for a shared URL. Use all 16 core queries
  in I–M for each attempted change, including withdrawals. This totals
  2,170 inputs before eligibility and admission. Count two independent
  confirmation processes and two one-sided statements per input (ratio
  and increment). Allocate .05 / 8680 to each statement. A conditional
  one-sided median bound is the largest order rank whose smaller
  binomial tail does not exceed that probability, hence the fourth of
  31 paired values in ascending order. Recalculate the two bounds on
  the original block records and use strict > 1.20 and > 2 µs. Require
  both confirmation processes and the same input. Preserve the original
  gate, endpoint, mode and de-duplication. Report the relative endpoint
  and its subset passing the extra time floor separately.
* Conditional order-statistic coverage assumes independent blocks with
  a common median in each process. Dependence between inputs or endpoints
  does not invalidate a union bound. Serial correlation, quantization,
  warmup effects and drift within a timing series remain concerns. Treat
  this as sensitivity to imposing a stringent criterion, not unconditional
  coverage for observed GPU workloads. Do not lower the primary threshold.
* Independently examine block order. Require a median ratio > 1.20 in
  each half (first 15 and last 15 of 31 blocks) in each process and in
  both execution orders (old comes before new or vice versa, ignoring
  any intervening comparisons). Log empty groups and require all groups
  present. No confidence claim for these descriptive splits. Compare the
  stricter result with the primary rule and with the unadjusted requirement
  applied to the screening process too. These are separate diagnostics.
* For I–M also summarize duplicate-old controls under the original and
  joint order-bound rules. They use the original block order but old
  versus the second copy, on every admitted held input, as a diagnostic
  outside the 8,680 statements. No exchange of old and duplicate old when
  computing the main comparisons. A–F have no such common control.
* Report pooled counts for the selected PRs and by frame, preserving the
  raw E row only inside E, as in FRAME_COUNTS.md. Confirm the raw medians
  and unadjusted intervals against every relevant confirmation input, using
  native_measurements to recover missing E differences. Recheck counts
  against frontier_counts. Archive each input's lower bounds, split-point
  medians and changes that fail the additional requirements.
