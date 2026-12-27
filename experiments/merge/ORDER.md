# Actual-order replication

Written after the first screen of the released cohort. The screen's input
costs and its four warnings among the 35 new changes were already visible.
History and dispatch policy results were unavailable. Keep the policies
defined in COHORT.md and their original independent confirmation labels.

Use all newly studied PRs with complete data admitted by the original single
development screen, separately by arm. For each PR, execute six policies in
fresh processes, three rounds, randomized across PRs and policies. No speed
exclusions. Each worker executes the common development case first, then
the first two additional cases for its strategy, or one if only one exists.
The uniform policy uses an independent permutation per round. Match the
seed for a given PR, round and input across policies. These are new inputs,
separate from both screen and confirmation measurements. Disk caches are
reused. Do not interpret this as fresh-build CI latency.

* Compute results at one and two queries, and at .25, 1 and 5 seconds with
  the same two-query cap, censoring at the first alarm. Always execute both
  inputs for auditing. No subsequent cost can influence an earlier decision.
  Charge the elapsed cost of every started query, including late queries.
  Exclude shared application start, imports and development input.
* Replay the **same prefixes** with pass-0 alarms and costs. Compare with
  actual order, plus replay with only the measured costs changed to separate
  timing decisions from cost effects. Distinguish PR detection from verifying
  the individual triggering case. The independent label may be elsewhere.
  Do not replace the exact uniform expectation in the main analysis by a
  three-draw estimate. This second analysis estimates transfer to a new run.
* Keep the original PR eligibility fixed. Separately tabulate re-admission
  stability. Flag any invalid comparison in this replication. No performance
  claim for a run with invalid results. Summarize over rounds within PR.
