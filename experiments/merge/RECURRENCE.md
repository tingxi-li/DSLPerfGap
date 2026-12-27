# Replaying cases from earlier changes on the same operator

Secondary analysis after observing the J, K, L and two M screens and
the controlled K3a and K4a results. This is a retrospective comparison of
changes, not validation of a new input selector. No new GPU timings,
projects or PRs. Retain the original [decision definitions](FRONTIER.md).

## Historical pairs

Use three review cohorts with repeated changes to the same named
operation. Use J, K and M primary comparisons only. I has an extra scan
diagnostic [outside the selected population](GGML.md). L has no repeated
selected operation. Use only the fixed 16 held inputs per PR. Never
substitute a development input or a later diagnostic. Enumerate every
chronologically ordered earlier/later pair in the same cohort and
operation, independently of its timing. Report all pairs. Primary pairs
are neighbors within the selected sample by recorded date. There can be
other intervening upstream commits. These comparisons may share PRs.

Require matching shape, dtype, operator parameters, layout and input
distribution labels. Use the complete parameter record for M, and the
fields listed in [recurrence.py](recurrence.py) for J and K. Require
bijection of the menus. Keep nonmatches with their overlap size. J and
K have PR-specific input seeds. Tests match input specifications, not
identical tensor bytes. The M hash overlap check from LM_EXEC is
mandatory. Use graph replays as primary and repeat with direct events.

Report the intersection of confirmed regressions and the number changing
between a confirmed loss and a confirmed gain. Record cases with no loss
at either endpoint. Include a case only if both menus are complete and
valid for both PRs. Separately report the subgroup with an admitted later
change and the subgroup with both changes admitted. For a historical
shortlist, rank inputs confirmed harmful on the earlier change first,
then by highest conservative lower bound in its two confirmation sessions,
then earlier input index. After those cases use the same lower-bound order.
Count how often the first 1, 2, 3 or 5 subsequently locate a confirmed
case on the later change under the first-screen definition. Compare
with exact uniform permutations and the five static rankings already
defined for the later change. Also report what happens when trying only
the old confirmed cases. Do not use later timings to order them. Charge
the time spent in the later screen only. Historical evidence is assumed
available, as in a regression-test archive.

## Checks on matched tensors

Show the same overlap statistics on two separately designed follow-ups:
K3a's 130 shared Softmax inputs, and K4a's 96 main shared GroupNorm
inputs. Both compare the same input values within each experiment.
K4a is a cross-project comparison without a chronology assumption.
Retain their original confirmation rules, evicted and repeated execution.
Condition on the selected inputs and changes. Count these only once
as mechanistic examples, not as additional historical pairs.
