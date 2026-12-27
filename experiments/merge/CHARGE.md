# S · Can a warning be confirmed inside the same budget?

This is a retrospective cost replay on the fixed I–M PR panels. It uses
no new CUDA jobs. I and J and preliminary K–M timings were available
when the two confirmation policies were specified. Retain earlier
selection, acceptance, alarms, reference labels, stop-on-warning results
and fixed rankings. Include every admitted PR from these five frames.
Each has exactly 16 additional test inputs. The intent proxies are the
study's. [Review evidence](REVIEW_EVIDENCE.md) identifies those actually
described in an upstream comparison.

## Cost accounting

For each PR, rank once and use the same permutation throughout the
decision. The first test of an input uses session 0. If it raises an
alarm, the two later measurements on this input are available to act as
the follow-up tests. Charge them even if the first follow-up alone would
have contradicted the original warning. These observations define the
reference labels as well. This is accounting for the cost of obtaining
those labels. No further independent quality estimate is implied.

* **alert** ends on the first on-time warning. It is scored as located
  if the input ultimately has a confirmed regression. The two extra tests
  used to score that warning are off the clock.
* **verify** ends on the first warning and pays for the follow-ups. A
  localization must finish both confirmations by the deadline.
* **resume** pays the same costs and, after an unconfirmed warning,
  may continue with the next as-yet untested input in the same order.

Compare 1, 2, 3 and 5 distinct input slots, or 0.25, 1 and 5 seconds per
PR. In count comparisons, record the additional calls, even though a
repeat consumes no new input slot. In time comparisons, start a stage
only if elapsed time is strictly below the cap. Count a stage finishing
exactly at the cap. Charge the full duration of late work. Startup and
the initial developer evaluation are sunk costs in each comparison.
Convert each observed cell duration to integer nanoseconds by nearest
rounding. Charge the recorded session's complete work on this cell,
including its preparation, checking, graph handling and all timer modes.
This intentionally measures our harness. Timing both paths can exceed
the expense of a lean single-path check. Reordering input compilation,
allocation and warming may change real elapsed costs. This replay cannot
represent new interpreter startup, build setup or an upper bound for a
different machine. [Order experiments](ORDER.md) examine actual scheduling
on separate cohorts.

Retain each original primary contrast including the direct launcher for I
and graphs for J–M. Repeat with a simultaneous 2 μs floor at first
warning and at both lower confirmation bounds. Treat the latter as a
sensitivity analysis.

## Exact random reference

With n inputs, fix candidate j and a set S of earlier inputs. None of S
may have stopped the decision. The probability of reaching this prefix
set followed by j in a uniformly random permutation before applying time
or count limits is

    |S|! (n − 1 − |S|)! / n! = 1 / (n × choose(n − 1, |S|))

Prefix cost depends only on the members of S under each rule. All stage
costs are positive. If the prefix fits strictly, every earlier stage also
fit. Sum the weights of subsets meeting each stage's start and completion
condition, then sum over j. The implementation keeps subset costs sorted
and uses their cumulative masses and first moments. Verify this calculation
against exhaustive permutations of small menus, the published count
calculation, and the five fixed time-limited orders. Preserve the gap to
the original 20,000-order Monte Carlo estimates for the random time limits.

Convolve the per-PR success probabilities to obtain the count distribution
for independent random orders on this finite panel. Report the tail mass
at the fixed order's observed count. Include a conservative simultaneous
bound across 5 fixed policies × 7 limits × 3 outcomes × 2 definitions.
These are conditional random-ranking comparisons. They are not p-values
for claims about all PRs. Subcohorts and leave-one-repository-out stress
tests are descriptive.

## Tables

* charge_menus.csv pins observed costs, alarms, outcomes and priorities.
* charge_decisions.csv is the per-PR decision. found counts a located
  warning under alert and a completed localization under verify or resume.
  open counts warnings without both follow-ups. alarms can exceed one
  under resume. first_alert refers to the chance of any on-time warning.
* charge_summary.csv sums decisions across the listed PRs. miss_rate uses
  confirmed regression PRs as denominator. lost_verification compares
  alert and verify, recovered compares resume and verify, and extra_seconds
  is the additional cost of resuming. Each of these three paired differences
  is repeated for convenience on the three decision rows.
