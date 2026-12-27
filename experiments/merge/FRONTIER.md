# Comparing stricter speedup requirements with extra tests

This is a secondary, within-menu analysis of the merge decision. Chosen
after seeing A–J outcomes and some K timings, before L and M timings. The
purpose is to quantify a tradeoff without choosing a particular cost
for blocking a change or comparing only a few convenient speedup cutoffs.

## Population and outcomes

Keep one primary observation per PR URL as in [BUDGET_PORTABILITY](BUDGET_PORTABILITY.md).
Also include the two additional panels [L](LANES_EXEC.md) and
[M](LM_EXEC.md). Use A for the repeated vLLM PR, excluding the duplicate
E attempt from joint counts. Show each original sample separately. List
all attempts and reasons a PR can contribute zero observations. Display
only decision denominators for which a PR is valid and already admitted
under its study's 1.10 rule. E uses its panel score. Use graph timing
in J–M and the original primary timing in each earlier sample. Report
L and M separately from the [earlier transfer check](BUDGET_PORTABILITY.md).
The common 16-query menus are a fixed review workload. Operators, authors
and input distributions are selected and correlated across these PRs.

Count a harmful change if a single held input's confirmation periods
both support a relative cost above 1.20. As a second question require
the same two lower limits on absolute cost above 2 microseconds, with a
corresponding screen requiring a measured change above 2 microseconds as
well as ratio above 1.20. Otherwise use the original relative screen.
Always use screen process 0 and confirmation processes 1 and 2. Call
a flag on a PR with no confirmed loss on its fixed menu an unsupported
block. A rate among those PRs is a conditional false-positive rate.
Passing the tests gives no guarantee on unseen inputs.

## What can a speedup cutoff achieve on this list?

Condition on the original admission. Keep the speedup score from process
zero fixed. Evaluate every strictly higher minimum requirement by
successively blocking the slowest remaining admitted group, keeping ties
together. Include the decisions to retain everything and to retain
nothing. Record the maximum number of harmful PRs blocked at each cap
on unsupported blocks. To compare at noninteger caps, also allow a
random mixture of any two such thresholds and constrain *expected*
unsupported blocks. For two points on either side use the affine
interpolation meeting that cap. Maximize over these and all feasible
single thresholds. A linear objective on this finite simplex intersected
with one budget half-space attains its optimum on a vertex or an edge.
This gives an upper bound for any distribution over speedup thresholds
on this observed list. Use full precision even for very close speedups.
It is an intentionally favorable bound selected using all outcome labels.
It has no held-out predictive interpretation.

## What do additional tests buy?

Keep the 1.10 entry requirement. Apply each frozen ordering and exact
uniform sampling without replacement for 1, 2, 3 and 5 additional queries.
Stop at the first alarm. Compare the number of harmful PRs flagged with
the threshold upper bound at the same expected number of unsupported
blocks. Also report how many first alarms actually locate a confirming
input. Only the additional tests can exhibit such a witness. Verify the
original decisions against the independent policy reports. Show elapsed
test seconds alongside these comparisons. Equal expected unsupported
blocks does not equalize test cost. A stronger cutoff takes no new timing,
but can lose many changes that appear beneficial. The primary fixed-order
transfer comparison uses the A–F choice without adapting it to any new
measurements. Include exact uniform and the other rules in all tables.
No significance test or winner selection on these summaries.
