# When is a model effect consistent across every measured input?

A deliberately strong **sensitivity analysis** for the 624 planned
settings in [the consumer ledger](CONSUMER_COVERAGE.md). The primary
model outcomes are unchanged. This check was designed after the
initial 552 deployment summaries and before the other 72 A100 timings.
It covers only the 17 overlapping PRs. It is not a correction over
all results in the study, a preregistration of the original study,
or a claim about all requests of a model.

## Estimand

For each setting, ask whether the median paired time ratio of
landing to parent exceeds 1.01 for **every** measured request group,
both historical parent measurements and both confirmation processes.
Ask the dual question below 0.99. A request group can be one fixed
image batch, text group or decoder input. In the complementary 72
deployments each process uses just one group. The statement is about
repeat timings under the actual fixed workloads. A result previously
confirmed for the median group need not pass this stronger check.
All request groups must contribute. Never use earlier screens or
untimed checks as extra samples.

Keep every numerical and A/A exclusion and every unresolved primary
result. A primary loss can only retain the loss claim or be left
undecided by the extra test, and similarly for a gain. Retain each PR
even if none of its eligible settings meets the stronger criterion.
Report the first stage that loses a primary direction as (i) at least
one constituent group's median does not clear the same 1% margin, or
(ii) all such medians clear it but the sign test is insufficient on
one or more groups. Do not treat either as a finding of equivalence.
Compare original and supplemental groups, preserve both local menus,
and keep attention on the count of PRs exhibiting a loss, a gain, or
both at different settings. No new screening policy is selected.

## Simultaneous directional statements

In each group, each confirmation, and against each baseline, use all
paired blocks from that comparison. For the slowdown direction, count
only ratios strictly above 1.01. For speedup count only ratios strictly
below 0.99. Count equality against the direction. Use exact comparisons
of the recorded values. Conditional on independent signs with one-sided
null probability at most 1/2 within a run of that comparison, the
tail at c favorable signs in b blocks is bounded by

    p = sum(comb(b, i) for i in range(c, b+1)) / 2**b.

For a uniform claim the null is a **union** of component nulls.
If the claim is false, at least one comparison is null. Requiring all
component p-values to pass bounds the probability of a false uniform
claim by the level of that one null test. The setting p-value is the
maximum of the component p-values. No independence across its components
is required. This is an intersection-union test. Test both directions at
every planned setting using the fixed cutoff 0.05 / (2 × 624). A union
bound then controls at 0.05 the chance of any false uniform directional
statement in this fixed family under the assumptions. It does not give
simultaneous two-sided intervals for every constituent comparison.
The primary gate and prior stability checks can only reduce the rejections.

| Shuffled paired blocks | Required signs in every component |
| ---: | ---: |
| 15 | 15 |
| 21 | 20 |
| 31 | 27 |

Besides passing settings, retain all component sizes, strict counts,
median ratios, request and run identifiers and both tail bounds.
For absent component data in a rejected setting keep the rejection and
do not impute data. If other block counts occur, compute the threshold
from the same exact formula and document the reason. Link the two
confirmation processes by setting, not by a presumed matching input.

Serial drift, autocorrelation, ties near recorded timing resolution,
model and workload selection, dependence on the same machine and
post hoc design all limit inference. Randomized arm order and independent
processes help address timing issues but do not establish independence
of signs. The raw decision tables are always the primary evidence.
A separate descriptive result requires every block in every comparison
to clear the threshold, without a significance claim.
