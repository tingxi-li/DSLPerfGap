# Equal test counts and equal time for the two added frameworks

This analysis follows the [fixed order study](FRAMEWORK_EXEC.md) and
[repeated calls](BURST.md). Additional time limits and inferential
checks are exploratory. No new GPU measurements are needed for them.
Rebuild through the burst stage in experiments.merge.verify.

## Distinct decisions

For each PR, let a point alarm if its first-process median ratio exceeds
1.20 and be a confirmed loss if the lower endpoints in both other
processes exceed 1.20. Test the 16 held inputs in order. The joint
endpoint asks whether any point in a prefix has both properties. The
review endpoint assumes all selected points receive confirmation.
They permit looking beyond the first alarm. The located endpoint
requires the first alarm itself to be confirmed. A hit only requires
an alarm somewhere in a PR with at least one confirmed loss.

The count experiment reuses the prescribed sizes of the prefix.
Compute each PR's random success probability by sampling uniformly
without replacement. If h of 16 points meet the joint criterion, the
probability of missing them with k draws is C(16−h,k)/C(16,k). The
distribution of the number of independent random lists succeeding on
the observed PR frame is a convolution of Bernoulli probabilities.
For each fixed strategy use the inclusive upper tail at that strategy's
observed number. For comparisons against minimum-first and alternating
extremes use a two-sided exact sign test on the discordant PRs. Report
the discordant counts alongside each tail. These are conditional
comparisons with multiple sizes and schedules, with no new holdout
reserved for testing a claim of superiority.

## Charging time

The per-PR limits are 50, 100, 250 and 500 ms, and 1, 2 and 5 seconds.
The unit of work is preparing, checking and measuring one input using
the process-zero records. Retain the time of the original graph phase
and preparation of that point. For the observed-launch policy, pay
all 16 preparation costs first in ledger order. Stop if the next
operation cannot start before the limit. Then use only the graph phase
cost for a point that has already been prepared. The program charges
the entire last started operation, including any overrun. Only a fully
completed alarm by the limit counts. A ready PR has enough budget left
to start the first measurement after any up-front preparation.

The limit controls when a result may count, not a hard preemption of
in-flight GPU work. The within column gives the cost of steps completed
by the cutoff. The seconds column includes any last unfinished step.
A first alarm ends testing even when unconfirmed. Ignore process
creation, compilation, imports, confirmation costs and elapsed time
outside those recorded portions. This replays an observed schedule.
It does not predict job-level CI billing or account for a different
warmup or memory-management strategy.

## Exact random timing baseline

Before the first alarm, the unordered set of j completed points can
only contain non-alarms. Its probability of occupying the first j
positions is 1/C(16,j). Its time is the sum of its recorded costs.
Given this set, each unseen item is equally likely to be next. Sum
these quantities across all subsets reached before each deadline to
obtain expected counts, timely and late alarms and costs without
Monte Carlo. To recover on-time cost, the last item in a completed
non-empty set has mean cost equal to that set's total divided by j.
Explicitly handle a non-alarm ending exactly on the deadline.

The test suite in test_fw_budgets.py enumerates every permutation of
a small example and all alarm masks, including deadlines ending exactly
on the last completed step. fw_budgets.py also checks the query-order
IDs and probabilities against the original strategy table.
