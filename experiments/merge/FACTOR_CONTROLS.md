# Does the effect of one intervention depend on another?

This evidence is a retrospective analysis of [GroupNorm](DIVISIBILITY.md),
[RMSNorm](TILE.md) and [the replacement study](ROLLOUT.md). We have seen
the published component estimates, including the almost flat eight-warp
control and the large same-count differences. No new PRs, inputs or GPU
jobs. Keep all original tables and decisions. The purpose of this addition
is to test paired differences directly, including at inputs where nothing
should change. No inference on how often this will happen on new PRs.

## The same operation

Use the 64 GroupNorm cases and all 24 RMSNorm cases where both tile sizes
are valid. Include both preparations, two confirmation processes and two
tails. In each of 31 blocks compute **three** ratios on shared inputs.
The first two compare withholding three divisibility facts to default
specialization in each execution configuration. The third divides the
first ratio by the second within the block.

* GroupNorm uses the Git merge kernel with a fixed 16,384-element tile.
  The first configuration has four warps, the second eight.
* RMSNorm uses the Git parent kernel. The first configuration has a tile
  of twice the center, the second the center. Both have four warps.
* Widths indivisible by 16 are negative controls. Prior readers check
  the emitted binaries. Verify the same binary within each comparison
  for the relevant fact removal at these widths. No counter inference.

Retain both process medians and intervals, plus their outer limits. A
ratio is materially higher if both lower bounds exceed 1.20, lower if
both upper bounds are below 1/1.20. For a narrow range require both
intervals inside the multiplicative factor 1.10. In all remaining cases
leave the answer open. Use the process-zero estimates for description
only. Cross-check component medians against the original per-run tables.

## The same count of replacements

Use all eight deployment settings of the GroupNorm extraction, with three
new folds of six inputs each. For a request and a reference capture,
compute the median within-block paired change divided by the all-old
reference in that same block, in percentage points. Use all 11 blocks.
Include all three location contrasts and the residual for the union
of the disjoint narrow and wide sets. In addition compute, **per
request**, the magnitude of the wide-minus-narrow change minus the
magnitude of the late-minus-early change. This endpoint tests which
contrast is larger in absolute value. The late/early plans preserve
the number of calls of each signature. The wide/narrow plans can also
change signature counts. These contrasts do not isolate position, array
shape or activation values. We do not change the original choice of sites.

Use the pooled median of 18 request estimates, with separate bounds for
each of two reference captures. Also reproduce every fold's original
point estimates. Classify effects above one percentage point, below
minus one, between those margins or unresolved. For the additional
magnitude endpoint also record support for a positive difference. Keep
the original validity and stability gates. No inference from pooling if
any run failed these checks. This sensitivity analysis assumes independent
request estimates with a common conditional median across processes.
It uses the same image batches across arms. Do not count positions,
blocks, repeated runs or references as independent requests.

## Simultaneous sensitivity

Assume independent observations with a common median within the population
targeted by each interval. The target for an operator is process-specific,
for a model the sensitivity analysis pools 18 requests as stated above.
Within each block pairing is preserved. Use order statistics 5 and 27
of 31 for the operator, 2 and 17 of 18 for the deployment. In the joint
family there are 88 × 2 × 3 × 2 × 2 = 2,112 operator endpoints and
8 × 5 × 2 × 2 = 160 deployment endpoints. The union bound is

    2112 × P[Bin(31,.5) ≤ 4] + 160 × P[Bin(18,.5) ≤ 1] < .05

No independence between endpoints is needed. Reusing a process can
introduce time dependence within endpoints. Drift, serial dependence,
different request populations, analysis selection and sampling of PRs
are not covered by this calculation. Exact sign bounds concern measured
times and do not remove timer rounding. The unpooled original results
remain available.
