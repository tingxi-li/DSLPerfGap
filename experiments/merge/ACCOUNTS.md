# How many different repositories and submitting accounts support a finding?

This is a secondary sample-dependence check. The historical A–J results,
some K–M measurements and the count of 110 submitting accounts in 174 PRs
are known. Do not change the decision for any PR, introduce a fitted
selection rule, or use an account as a proxy for contributor skill.

## Unit

Use the canonical PR URL, with the same one-per-change rule as
[the threshold audit](FRONTIER.md). Retrieve the public PR records through
GitHub. Compare their head, merge SHA and merge status with the earlier
records. A landed PyTorch PR is included under the original landing
convention. Use numerical GitHub user IDs for equality only. Label the
resulting partitions in order of first occurrence by canonical URL. Keep
the URL and the grouping label, omit the source IDs and names. These
labels are local to this table. Two PRs of one account can involve
different collaborating developers. One person may use multiple accounts.
A given repository can include unrelated components. Different
repositories can share algorithms, contributors, vendors or code.

## Questions

* For each relevant sample, how many repositories and submitting accounts
  contributed attempted, eligible and admitted PRs? How many different
  repositories and accounts show a confirmed loss?
* If one keeps a single **admitted** PR per account, what are the smallest
  and largest possible numbers showing a confirmed loss? The lower end
  counts accounts for which every admitted PR has a loss, the upper end
  those with any. Also report a uniform within-account expectation. Repeat
  for repository strata. These are selection bounds on the measured list.
* How many confirmed examples can be selected with no two sharing either
  the submitting account or repository? Use a bipartite maximum matching
  with vertices for the two types of groups. Supply an equally sized
  vertex cover as an independent optimality certificate. Among several
  possible PRs for the same edge, use the first URL in lexical order.
* How do these conclusions change when requiring repeated admission,
  imposing the 2 µs absolute margin as well as the relative margin, or
  applying both conditions? Keep I–M separate, and show A–F with one
  decision per PR. Also consider the narrower I–M panel that matched
  numerical performance reports and passed the threshold on the public
  numbers as well as locally. Keep the panel gate for the latter.
  The joint list is for counting coverage only.

The matching documents nonoverlap on **two observed attributes**. It
cannot establish statistical independence, prevalence, a lower bound on
independent implementations or causality. These heterogeneous PRs do not
form a random sample. Interpret one repository and one account as units
of sensitivity analysis only.
