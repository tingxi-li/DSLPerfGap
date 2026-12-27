# Can the available workloads actually isolate a change in performance?

Secondary analysis. All A–E outcomes and the input lists were available
when designing this check. The three F grids had passed preflight but had
no complete timing data. Do not add these observations to any PR count.

For each complete PR grid in A–F (report per arm, the repeated vLLM
#20331 separately in E), take every unordered pair of distinct rows.
Keep both development and non-development rows. Also report a version
without any development row. Keep matching separate from admission.
Compare the explicit JSON arguments after removing the workload label.
Addresses, RNG seeds, realized values and run order may differ. Even a
one-parameter match in this analysis is observational. A parameter can
change more than one feature of the actual computation. Never infer a
causal effect from a pair alone.

* A field is one top-level argument. A **coordinate** is a scalar value,
  including a single leaf of a fixed-structure array. Changing the length,
  rank or nesting is not a single coordinate, nor is changing multiple
  entries of a query list together. Keep a separate flag for one top-level
  field including such compound changes. Keep all differences on file.
  For any independently confirmed regression find the closest certified
  gain in field count. Retain all ties in the detailed table.
* Classify single-coordinate changes as geometry, precision/encoding,
  layout, distribution or an operator setting. Include axes, top-k,
  grouping and runtime options under settings. Treat a batch-size
  sentinel changing rank as layout. An indexing axis choice or enabling
  weights is a setting, not a distribution. Record exact field names and
  values. Tag adjacent integer geometry pairs at a power of two ≥8
  (one endpoint is the power and the other differs by 1). Separately flag
  pairs that change the original static path category. Differences can
  span categories. Do not use the path category as an extra matching key.
* Define a repeatable difference in relative performance as one endpoint
  having a new/old time ratio >1.20 times the other in **both**
  confirmations in the same direction. Show observed medians and a
  simultaneous lower bound, using all pairwise comparisons without
  treating them as independent. Also compare whether one endpoint is
  a certified gain and the other a confirmed regression per COHORT.md
  and separately under simultaneous bounds. A difference between two
  large gains need not be a regression.
* For the simultaneous check construct two-sided order-statistic bounds
  on each of the two confirmation medians per cell. Allocate 0.05 over
  both tails, both confirmations, and all 1,483 planned A–F inputs,
  including failures and duplicated PRs. This gives ranks 4 and 28 of
  the 31 ratios. The per-process independent-pairs assumption is the
  same as STABILITY.md. No independence across inputs, PRs or the many
  pairs sharing a cell is required for this union bound. Divide the lower
  endpoint for the higher ratio by the upper for the lower. Require the
  same orientation across processes. A separate sensitivity also requires
  a median change over 2 microseconds in magnitude at one endpoint with
  consistent sign across processes. Absolute time is descriptive there.
* Report how many PRs allow each contrast, and how many of those show
  sensitivity, at least one reversal and repeated changes between two
  gains. Use a PR once per category, never number of matching edges as
  the number of independent samples. Rates depend on grid density.
  For sensitivity to selecting among many pairs also report a single
  preordered pair per PR and category. Prioritize the smallest absolute
  difference on positive scalar integer coordinates in geometry
  (relative to the larger). Otherwise use the original pair of indices
  in increasing lexicographic order. The general group of all coordinates
  uses index order only. Independent mechanisms and real caller tests
  are assessed elsewhere.
