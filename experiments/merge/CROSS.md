# Fill in missing comparisons around the recorded reversals

Post hoc, triggered by MATCH.md. All A–E results, prior GT workloads and
most of the first two model passes were visible. This experiment measures
new combinations and independently repeats both endpoints. It cannot be
used to discover more independent PRs or estimate prevalence. No timing
from this crossing experiment was available when fixing the design.

* Use **every** input in A and B with an independently confirmed slowdown
  after the original admission and the two changes in E with at least one
  confirmed loss on the complete grids, including the E repeat of #20331
  and the non-admitted #19233. Compare the two E changes separately.
  For each loss pair it with the certified gain having the fewest changed
  top-level fields. Break ties by the lowest original input index with
  the same parameter structure. For #12859 at rank three this selects input 10. The fixed set of pairs is in
  cross_pairs.csv. On a new machine replay these pairs even if labels
  change. Preserve failed endpoint replications.
* Build the full Cartesian product between the two levels of each changed
  scalar. For FlagGems unfold each extent in shape and the reduction axis.
  For #16828 separate each variable query length and use the vector of
  three KV lengths as one factor (test the three requests' history as one
  change). Do not call a change of that vector a single scalar change.
  Retain only valid attention lengths, divisible GroupNorm channels, and
  projection inputs satisfying the original #13321 dispatch condition
  M×topk/E ≤ 6. The last comparison describes an isolated GEMM, not the
  complete layer. Only group-valid and block-aligned K may launch.
  Keep exclusions in cross_design.csv. Reuse one observation for identical
  corners of overlapping grids for a change. No weighting by number of corners.
* Use the COHORT.md, HISTORY.md or NATIVE.md routines with the original
  implementations, wrappers and numerical checks. Time all valid corners in
  randomized order per process. Use the same per-block RNG seeds and
  randomized revision order across all corners of a PR in the same process.
  As in the primary study, change seeds across blocks and processes. Equal
  seeds do not imply identical data at different shapes. In particular the
  ANY input density follows the reduced extent and argmax inputs are
  distinct along that axis. This identifies effects of *settings* with
  their normal generators. The fixed-value, layout, synchronization and
  module controls elsewhere have stronger causal specificity.
* Three fresh processes per change, three warm-ups and 31 old/new timing
  pairs. As an independent replication require the **same** label on all
  three passes for the new gain or loss classifications. Use the original
  median bootstrap interval, and separately a two-sided simultaneous order
  bound over all unique scheduled cells, all three processes and both tails.
  Retain individual measurements, not only categorical labels. A failed
  correctness check prevents classification. Never replace an invalid run
  with a successful one for the same inputs.
* Count changes, pairs and endpoint replications separately. For each
  reproduced pair, list any edge with a confirmed gain at one end and a
  confirmed loss at the other. A reversal on a compound length vector,
  an intermediate result between thresholds or a change only in degree
  of speedup does not qualify as a scalar reversal. Also show how often
  changing a single setting at the original losing corner suffices to
  restore the gain. Record the minimum number of factors needed and an
  exact list of all ties. Do not impute missing corners. Do not infer
  necessity of a factor across untested levels. Predictions on these
  intentionally difficult inputs do not measure testing-policy recall.
