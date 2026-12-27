# Independent check of the timing decisions

From the repository or the unzipped archive run
`python3 -I -S experiments/merge/recheck.py`. It uses Python 3.12 and no
third-party packages. The two indexes supply the PR identities, file
locations, eligibility, dev versus held assignment and duplicate choice.
It independently extracts all 6,648 matched series for selected eligible
changes, uses the old and new latencies to reconstruct the 1.10× development
gate (geometric mean over the assigned panel, without any member
over 1.20 new/old), verifies the repeated admission, and checks both confirmation
processes even in the absence of an initial alarm. The summary inputs
and output labels are checked after recomputation. This audit assumes
the index exclusions, plan and raw logs. Use the full verifier to check
the sampling and numerical records.

The original standalone reader checked only the mean development
speedup. It now also checks the worst-row requirement of E and verifies
the development result for all three processes. All E development rows
in the deduplicated inventory were within 1.20. The original experiment
always applied both checks. No decision or measured outcome changed.

With 31 paired ratios, a bootstrap median falls within the first k ranks
exactly when at least 16 of 31 independent draws are among those ranks.
The binomial tail at k/31 first reaches 2.5% at k=11. By symmetry the
upper endpoint is the 21st order statistic. The same applies to paired
time differences. These analytic endpoints match the original finite
resampling estimates for every eligible series. Ties preserve the values
at these ranks. The simultaneous control instead uses the one-sided
sign-test tail at 0.5, allocating 0.05 across 2,170 planned held inputs,
two confirmation processes and two metrics. Its lower bound is the
fourth smallest value. Both calculations assume independent observations
within process. They do not compensate for drift or establish a frequency
in the wider population of changes.
