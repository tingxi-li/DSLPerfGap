# Confirming one or two alerts after completing a screen

This is a retrospective analysis of existing measurements, written after
observing A–L and at least two rounds in M. No change to eligibility, the
original gate, the registered test order or the confirmation requirement.
It supplements the decisions based on short prefixes with a **different**
question. A developer may already have measured every public test and
additional configuration once. If several of those inputs show a loss,
which case should be sent for more expensive reproduction? The full
screen is required before ranking here. No comparison of this procedure
with the time or coverage of one or two tests from scratch.

## Selection and costs

Use one row per PR URL as in [FRONTIER](FRONTIER.md), including excluded
and below-gate rows in the inventory. Keep the A extraction for the
duplicated E URL. For each originally admitted PR, screen its entire
held menu using the original process-zero measurements. Reserve the
other two processes exclusively for verification.

* The relative rule flags every median new/old above 1.20. The stricter
  rule also requires a paired median increase above 2 μs. Match the
  latter to the confirmation labels that require both interval criteria.
* For each rule, compare descending median ratio, descending median
  absolute increase in microseconds, and uniform random sampling without
  replacement from the same set of alerts. Break ties by ascending
  original input index. Never rank by a confirmation statistic. A higher
  absolute increase can correspond to a smaller ratio. Do not switch
  ranking after seeing the other two process measurements.
* Allow one or two distinct alerts for verification. Send the whole
  chosen batch for both confirmation runs, even if one suffices. A PR is
  located when at least one of the chosen alerts is itself confirmed.
  Charge two extra configuration evaluations per selected alert and
  report the complete first-pass menu separately. Unused slots are free.
  The archived measurements of unselected alerts are used only to
  estimate attainable coverage on the fixed menu. The uniform entry
  uses the exact hypergeometric probability. Elapsed costs are not
  controlled in this comparison.
* Split misses into no confirmed input among the first-pass alerts,
  and failure to choose such an input when one was available. Report
  the number of PRs that only have unsupported alerts separately.
  A PR with no confirming input in this menu may still have an
  unmeasured problem elsewhere.
* Retain the first ranked relative alert and its two independent
  confirmation measurements for **every** PR that had an alert, even
  when that input did not confirm. The summary card does not show a
  confirmation-selected maximum. In the full cell file, retain every
  eligible input with source index, old latency, both paired effects,
  evidence for each absolute and relative label, and rank. Ratios and
  median time differences are separate paired statistics.
* Do not pool the fixed 16-query cohort with earlier frames for a claim
  about a new project. The combined row gives observed counts across
  the inventory only. The repeated PR URL belongs once to the aggregate
  and once to each of its source frames when those are shown separately.
  Do not infer population prevalence, rank significance or a new
  general testing technique from this descriptive comparison.
