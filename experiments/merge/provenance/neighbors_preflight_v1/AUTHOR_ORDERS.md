# Do two extra measurements work when run immediately after a public suite?

Before collecting any measurements on the new single-argument sweep, fix
a fresh-process experiment on the same two sets of 9 and 8 previously
admitted PRs. The historical timings from the original study and its
16 held inputs are known. See [the grid](NEIGHBORS.md) and
[policies](NEIGHBORS_BUDGET.md). No new independent PRs. Do not use
the outcomes of the sweep to choose policies or drop difficult changes.
The estimate concerns testing added to the author's recorded inputs
in our checking harness. The original project's benchmark script and
CI policy need not operate this way.

## Execution

Use all 17 changes, three rounds and eight policies. For each combination,
use a separate Python process and the same parent and merge binaries
as the sweep. Use the already preflighted menu. Within each round shuffle
the 136 isolated jobs. Test the entire public suite of that PR first,
shuffled once per PR per round. Append the first two distinct extra
inputs prescribed by the frozen order. Uniform uses one separately
shuffled ordering in each round. Complete both extras for audit even
if the first raises an alarm. Keep all invalid and interrupted records.
No compilation comparison, training code, weights or hardware counters.

Use three fresh draw slots 4 to 6 in the existing single-argument
harness. Fix input draws, the order of public inputs and the order of
the timing arms within any given input across policies in a round.
Keep the same cases in different policies, even when the two choices
coincide. This makes the size of run-to-run disagreement visible for
identical choices. Neither 24 jobs for one PR nor duplicate choices
provide independent evidence about other PRs. The primary schedule
remains direct for llama.cpp and graph replay for the other projects.
The same checks and 31-block interleaved schedule run in both modes.
Measure cost with the same full input timer, including all setup inside
the tested function. Exclude interpreter or application startup, library
initialization, the outer allocator clear and the separate preflight.
Time the temporary additional checks in the environment inherited from
the common benchmark. Keep both references, but alert with just one
as in the original single-pass screen.

## Decisions

The primary denominator is the original fixed list. The endpoint is
locating a regression on the first alarming input in at most two extra
tests. Ground truth is the confirmation on that exact input in the
separate sweep. Require both references in each of the two independent
confirmation processes as specified in NEIGHBORS. A PR has a loss when
at least one of its deduplicated extra inputs has a loss. This refers
only to the measured list of inputs. An alarm is a valid, completed
test for which the median new/old latency ratio in the primary mode
exceeds 1.20. Halt the decision on the first such alarm. Inputs that
fail checks consume their budget and cannot alert. Retain each
failure separately. Report hit, located, unsupported, unconfirmed
and missed counts as for the full sweep. Report the subset that
would also pass the original aggregate speed and per-input gate on
the public inputs in this actual run. Do not refine the fixed sample.

1. Count budgets of one and two, without a time cap.
2. At most two inputs and at most 0.25 or 1 additional second per PR.
3. At most two inputs and extra time equal to 25% or 100% of that
   process's measured public suite cost. Use 100% as the main time
   comparison. A two-test cap need not imply a small added cost.
4. The next test starts only with budget remaining. Charge its full
   time, including overruns. A late alarm does not count. Use the
   recorded cost only for its own input. This is sequential censoring
   of a real run, without predicting the next cost. No preemption.
5. Keep the same prefixes and compute the same decisions with the
   full-sweep screen measurements. Compare actual alerts with replay.
   Separately substitute only the alerts or only the measured costs
   of the actual-order run. Change the public time denominator along
   with the input costs. Report disagreement in which PRs were
   located, including cancellations in aggregate scores. Differences
   can include fresh draws, execution order, allocator state and
   device conditions. They do not isolate a causal effect of ordering.
6. Summarize paired decisions across rounds within each PR, with
   each PR weighted once. Keep both panels separate. Three realized
   random prefixes per PR have high sampling uncertainty. The random
   reference for comparing to a general random order remains the exact
   or simulated expectation on the full sweep, with its stated menu
   and costs. Do not use these three random choices to rank the rules.

The expanded time budget includes a potentially expensive public
benchmark. Always report its absolute cost separately. A threshold
of 1.20 can discard useful improvements in small or frequent kernels,
and a located loss need not cause a model-level slowdown.
