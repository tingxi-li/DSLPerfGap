# What travels with the speedup, and what disappears in an average?

An **exploratory** analysis after seeing the full [primary A100
inventory](RESULT_INDEX.md), simultaneous loss counts, several
case-specific checks and earlier [opportunity study](OPPORTUNITY.md).
No new GPU timings, PRs, gates, trained classifiers or input choices.
This analysis reuses the original 125 admissions and the 1,533 held
comparisons only. It separates questions which a count of 18 PRs with
confirmed regressions cannot answer. All statements concern the measured
input lists.

## What do the two confirmation processes establish?

Use the ratio of new time to parent time. The process-specific target
for each input is the median of paired ratios, conditional on that
process. For a threshold t, ask whether the ratio stays at or below t
on *every* held input in both confirmations. Also ask whether the
**same input** repeatedly exceeds t in both confirmations.

* Use t = 1/1.10, 1 and 1.20. They ask about retaining the development
  speedup requirement, avoiding a slowdown, or avoiding a slowdown
  exceeding 20%. Equality belongs to the at-or-below side. Analyze per
  held input even for the three E changes that passed a panel gate.
  Never infer a universal performance guarantee beyond tested inputs.
* For an input, take the largest upper endpoint and the smallest
  lower endpoint over both processes. For a PR, take the maximum over
  inputs of each of these two numbers independently, U and L. Report
  **supported** if U ≤ t, **contradicted** if L > t, **undecided**
  otherwise. A crossing seen only once does not meet the repeated
  contradiction criterion. L is a lower bound on the largest
  *replicated* penalty. U is an upper bound covering both processes.
  The endpoints can be set by different inputs and do not form an
  ordinary confidence interval for the mean change. Save the two
  attaining indices separately, breaking ties by lowest input index.
* First retain the two ordinary paired median intervals per input,
  using their original endpoints. This reproduces the primary loss
  definition. These intervals do not promise simultaneous coverage.
  Separately compute order bounds on the raw pairs for **both tails
  of ratios**. Include all 2,170 planned held cases, including
  withdrawn and duplicate frames. Also budget all 52 × 16 planned
  contrasts with the second old copy in I–M. Each case has two
  confirmation processes. Allocate 0.05 over (2170 + 832) × 2 × 2 =
  12,008 one-sided statements. This uses the 4th and 28th ordered
  ratios of 31. This is a separate family from [ratio and absolute
  loss](SIMULTANEOUS.md). The lower ratio bound is unchanged.
  Add a sensitivity in I–M requiring agreement against both the original
  and the second copy. Use new / copy on matched blocks, never infer
  that ratio from a quotient of medians. Require both processes against
  both denominators for a contradiction, just as for support. Keep the
  PR list fixed, regardless of the copy's results.
* The simultaneous analysis assumes independent blocks sharing a
  process-specific median. Correlation between inputs or denominators
  requires no extra independence assumption for the union bound.
  Autocorrelation within a block series, timing discretization and
  drift remain limitations. No adjustment for case selection. An open
  result is neither a verified lack of change nor a verified loss.

## Same measurements, different use of the data

Ignore all development inputs, including the development panel in E.
For each already admitted PR, imagine seeing **all** the held timings
in process 0. Do not select inputs, charge the same full screening
work for all summaries, and do not stop early. Compare what would
still pass each of the following hypothetical checks on the held set.

1. A geometric mean speedup of at least 1.10, giving one vote per
   held row. Invert the geometric mean of paired median cost ratios.
2. A speedup of at least 1.10 from summing marginal median old times
   and dividing by the sum of marginal median new times. This models
   the arithmetic of one call per row. Marginal medians need not give
   the same result as paired ratios. It is not a model time, service
   time or throughput measurement.
3. Each of these two checks plus no row with median cost ratio >1.20.
4. No row over 1.20 alone. Separately, require that *every* row meet
   the 1.10 requirement.

Report the PRs that pass with and without a confirmed regression, and
separate the unconfirmed PRs that a rule would block. The process-zero
rules are evaluated on independent repeat measurements of those same
inputs, *not* on a new list. Repeat on A–F and on the 39 admissions
with 16 held rows each in I–M. Also show all frames separately, the
nine admitted by both the public numbers and local panel in I–M, and
PRs with repeated development admission. Keep rows as measured even if
metadata repeat, as in the primary ledger. These are overlapping subsets.

Check whether geometric mean speedup and a repeated loss can coexist
even in the two confirmation processes *themselves*. For each
process and denominator, invert the geometric mean of upper endpoints
to bound the speedup from below. Take the minimum of these bounds.
For the converse bound take the maximum of the inverted geometric means
of lower endpoints. These transformations use monotonicity of the
geometric mean, without an independence assumption across inputs.
Use only the simultaneous version for a simultaneous interpretation.
Show the geometric comparison, not the marginal sum, with such bounds.

Store which process-zero input had the largest cost ratio, irrespective
of the confirmation outcomes. Keep its confirmation flag visible.
Also save row-level endpoints and effects so the result can be traced to
both raw confirmations. Avoid implying that any particular project used
these aggregation rules, that all inputs have the same real frequency,
that the absence of a measured regression proves safety, or that a
stricter gate is always preferable.
