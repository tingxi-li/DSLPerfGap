# How does the apparent transfer change with the number of inputs?

An explanatory analysis after seeing all A–E labels. Repeat separately
on F. Keep the original one-input screen and confirmation decisions. Use
the unit of a workload entry, including the recorded near-duplicates in
one PR. IDENTITY.md covers exact menu sensitivity. Do not pool cohorts.
E has a multi-input development gate and is excluded here.

* For every complete admitted change, label each additional workload by
  the held-out intervals as a certified gain, a certified regression, or
  neither. Gains and regressions are mutually exclusive. No use of screen
  alerts in this analysis. This asks about coverage available even with
  perfect information about each chosen test. The calculation has no
  early exit and does not estimate cost of an actual CI policy.
* Draw k tests uniformly without replacement from each finite list of n.
  With g gains and h regressions, the probability of all gains is
  choose(g,k)/choose(n,k). That of seeing any regression is
  1−choose(n−h,k)/choose(n,k). The rest have no encountered regressions
  but some loss of assurance of a speedup. If the full list has a
  regression report both ways to miss it, including when every selected
  workload still shows certified gain. Also tabulate apparent all-gain
  changes in which the full menu has an uncertified result.
* Report k=1,2,3,5 and the full menu. First hold the exact set of PRs
  with at least five additional workloads fixed across all budgets. As
  a sensitivity include all PRs, exhausting shorter menus. Equal weight
  to each change within a group. For fixed priorities reuse the original
  ordering without early exit. Uniform numbers are expectations, no
  optimizer has access to the independent labels. Distributions of counts
  use independent random choices across PRs for fixed measurements. No
  sampling interpretation for unobserved workloads or new PRs.
