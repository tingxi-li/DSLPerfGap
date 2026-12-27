# Equal-count and time-limited tests close to published inputs

This is an additional, conditional review study of the same 9 and 8
public-panel changes. The new inputs are derived from their own examples,
without using the 16 original held outcomes to choose edits or to rank
them. The old outcomes were visible when choosing the question to study.
See [the neighborhood protocol](NEIGHBORS.md) and the [pre-timing
table](neighbors_order.csv). Keep the panels separate and count at most
one located change per PR. No superiority claim on new PRs. Every rule
has access to the fixed list of supplemental input descriptors and the
original benchmark metadata but no new timing, generated launch data,
monitors or hardware counters.

1. Size is logical input plus output element count on the principal
   tensors. Count one element per returned score-index pair, ignore
   weights, statistics, index inputs, bytes and temporaries. Sort ascending
   with frozen input ID for ties, descending by reversing the list, and
   alternate from the two ends starting with the smaller case.
2. Unit-first visits each origin in the frozen order, and each axis in
   [the generator](neighbors_design.py) in order, first for all +1
   proposals and then all −1 proposals. Small-axis-first uses the same
   traversal but changes each argument to its permitted minimum.
3. Boundary-first takes the preceding binary power b, b+1 and b−1 for
   each origin and axis before moving to another axis. Already measured
   public inputs, duplicates and unsupported edits incur no extra test.
   This rule is generic and can miss a program's actual tile boundary.
4. Path-first uses the existing workload classification for the primary
   grid in each project. Pick the first occurrence per unseen class in
   the alternating sequence. These are argument-based approximations to
   branches, not trace measurements. When the original public examples
   already cover every proposed class this policy equals alternating
   extremes. Complete each partial order with remaining inputs in the
   same alternating order, without repeats.
5. Compare every order with uniform draws without replacement on these
   same supplemental inputs. The finite-list count baseline is exact.
   Use 8,192 independent shuffled orders per PR for the time baseline,
   Python Random with seed 310670000 plus the PR number. Couple trials
   over time limits within a PR. Report Monte Carlo standard error on
   the number located. Keep unresolved and invalid inputs in the cost
   and draw population. No decisions on other observed menus enter this
   replay.

## What counts

Use the original 17 fixed admissions. For each PR use the per-input
reference validation, numerical checks and primary schedule of
NEIGHBORS. Screen with a process-zero paired median new/old strictly
above 1.20 on a valid timed input. Test up to 1, 2, 5, 10 or 20 distinct
supplemental inputs, stopping on the first screen alarm. A hit means
the PR has a confirmed loss somewhere on this fresh supplemental list.
A location additionally requires the very input that raised the first
alarm to have a confirmed loss. Count alarmed PRs with no confirmed loss
in this menu separately. That number does not estimate false positives
in production.

Measure cost in the actual process-zero elapsed time to check the input,
including both modes, transfers within the test procedure, preparation
and output checks. Exclude binary loading, process startup, allocator
cache clear between inputs, dry commissioning and later confirmation
runs. This is a replay of the recorded time of the existing two-mode
harness, not timing the execution of the proposed order in a CI service.
Use each cost once. Budgeting 0.1, 0.25, 1, 5 and 30 seconds per change,
start the next whole test only with time remaining. Charge its entire
duration including an overrun. The alarm must finish by the limit.
No time cap is a preemption guarantee. Report count, time, overrun
and unsupported alarms, retaining unconfirmed and invalid cases.

Compare two tests per PR as the main count illustration. Show all
budgets and orders. Report the fixed-panel random range, without treating
individual rows or the sampled permutations as independent PRs. A test
that finds a previously known loss in this new experiment only counts
as a hit on this measured menu. Also distinguish direct reversals relative
to a specific public example in the neighborhood study. No order or
decision threshold will be tuned on the new sweep.
