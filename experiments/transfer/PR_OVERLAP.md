# Correction to the novelty of the eleven histories

**Use ten additional PRs and one repeat.** The sentence in the frozen
[plan](PLAN.md) saying that all eleven were unseen in timings is wrong.
An automatic join on the case-folded PR URL in the historical
[change index](../merge/results/tables/change_index.csv) found one
overlap. The new checker stopped on this assertion during the first
screening process series, before inspecting the new latency contrasts
or running any confirmation process. The earlier query had independently
found the same change. The timing design, evidence rules, eligibility
by implementation and all measurements stay frozen. No replacement.

* [FlashInfer #5614](https://github.com/flashinfer-ai/flashinfer/pull/5614)
  was already in C, including the same landing commit. It passed the
  earlier development gate with no confirmed regression in its 12 held-out
  inputs. The new split intervention tests it again. It is a separate
  retest in all independent-change summaries, neither a new PR nor a
  further independent family. Report the original planned set as well.
* The plan retains five packed-parent L changes, one reserved-parent L0
  negative control, and five G changes. Nine L or G changes are outside
  the 174. The alternative involving no project overlap at all leaves
  four L changes, L0 and two G changes. This last set is a stricter
  check on repository dependence. One group of code per repository
  does not imply statistical independence, lack of shared algorithms
  or control for project selection.
* In the tree at 81ab879, searching tracked text sources, JSON, CSV
  and Markdown for the eleven landing SHAs, PR URLs and head SHAs
  finds FlashInfer in prior results and the llama.cpp landing only in
  the upstream build tag ledger. The latter lists a tag and commit,
  with no workload measurement. All overlap statements are relative
  to these recorded data. No claim is made about unseen results of
  third parties or lack of familiarity with the source.
