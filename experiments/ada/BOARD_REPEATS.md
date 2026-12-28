# Between-board sensitivity

The initial comparison assigns a complete PR or model panel to one physical
GPU. The three other Ada cards provide a way to examine board dependence
without changing the comparison's denominator. This sensitivity was designed
after the initial comparison. It is separate from both that analysis and the
fixed-input check.

* Replay the full primary schedule on each board, retaining the initial
  assignment in its original slot and running all other slots afresh.
  Repeat the probes on each physical card. Respect the same withdrawals,
  diagnostic designation and numerical checks. Do not reuse a different
  board's probe, timing sample or gate decision.
* Use the original code, CUDA-visible UUID, clock guard, private compiler
  cache per GPU, fresh processes per trial, tensor generation, RNG streams
  and estimator. Retain the initial measurement even if the other boards
  give a different decision. Execution time and prior cache state may differ.
* Inspect each board separately. Count changes in eligibility, admission
  and confirmed regressions by PR. For the input transitions freeze the
  A100 admission and require eligibility on all four cards. Give exact
  counts for zero through four Ada confirmations. Mark any inputs going
  from A100 loss to gain or gain to loss on all four boards.
* The unit of replication here is the board. The same PR, invocation or
  input on several boards is one workload. Do not pool timing blocks,
  select a favored replicate or treat the replays as additional distinct PRs.
