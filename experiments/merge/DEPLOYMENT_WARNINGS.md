# Can a pre-merge warning distinguish the deployments of one change?

A descriptive follow-up, formulated after seeing the earlier model results,
the LMDeploy and PyTorch screens, some first confirmations, and the
original GroupNorm and attention reversals. Use the unchanged decisions
and settings in [the original panel](VIEWS.md) and [J–M](LATER_TRANSFER.md).
No new PR, GPU timing, numerical acceptance, selection or claim that a
model measurement is a preregistered holdout.

## Two distinct questions

1. A maintainer can flag one PR as potentially harmful. Does that warning
   apply to every model workload we measured for that PR? Even perfect
   knowledge that it regresses somewhere might not distinguish deployments.
2. Given a particular deployment, can a screen of the operator actually
   invoked there or a first model run distinguish those cases? This is a
   diagnostic of the information provided by different tests. The input
   construction, clocks, number of extra model runs and costs differ.
   The equal-operator-budget comparisons remain in [the RQ1
   analysis](FRONTIER.md). Calling an affected PR worthy of investigation
   may be entirely appropriate even if most settings would benefit from it.

### Decision and denominators

The unit for a deployment is one model setting, with **all** eligible
locations changed versus the historical parent. Keep 227 original settings
across 12 URLs and 314 later settings across eight others separate. Use the
historical attention integration once in the first study. Preserve excluded,
unstable and bypass counts and unresolved directions from [MODEL_PAIRS](MODEL_PAIRS.md).
As there, status must be eligible in all three scopes and both confirmation
processes must agree under each available old baseline. For the earlier
attention intervention there is no local duplicate. The whole forward
always has two old baselines. Never skip a setting when
forming the list of PRs.

Report both the subset admitted in RQ1 and all selected URLs. Within these
display all and multi-location cases, and a subset with the same historical
source class. The first study switches from the released extraction in the
review to a Git implementation in two deployments. The recorded review
does not estimate performance on the model's inputs. A same-class
deployment can still differ in layout, data, integration and timer.
Only couple the **warning decision** by URL. This is never a same-input
sensitivity or specificity estimate for RQ1.

Classify the deployment outcome by its pre-existing 1% label. Repeat at
2%. The main binary comparison keeps clear regressions versus clear gains
and bounded changes combined. A second comparison retains opposing
directions alone. Undecided measurements never count as benign. Preserve
the four categories in all tabulations. Report any alert on unresolved
settings separately. No pooling across panels, implication that the
authors merged an inappropriate change, inferred production workload
frequency, or inference about unsampled cases.

### Warnings

Use only process zero for warning decisions.

* **One PR-level signal.** For admitted changes carry over the ranking
  calculations from RQ1 as a warning for all of its settings. Marginal
  probabilities from exact uniform sampling refer to a *single* common
  draw per PR. Reproduce first warnings for two extra queries under each
  policy and the flag from checking every extra input. A warning need
  not have been confirmed at its own input. No pass 1 or 2 information
  enters the flags. Keep both always and never warning as references.
* **Model-specific inputs.** Evaluate one preselected local call as in
  the transfer studies. Use a 20% slowdown threshold. Also require
  a paired difference above 2 microseconds as a sensitivity check.
  Separately try the deployment margin itself at this local invocation.
  Then compare a full-model screen with just that location changed and
  one with all locations changed. Warn if the process-zero median ratio
  exceeds 1.01 or 1.02, respectively for the main and second comparisons.
  Full and single coincide on one-location models. One model run here
  means all timed requests and blocks of that stage in process zero.
  For local and full measurements use the study's actual preparation.
  Direct model screening is a repeated measurement on the same named
  setting. It has a substantial information and cost advantage.
* **Additive estimate.** Reuse the arithmetic in [CHOICE](CHOICE.md).
  Multiply the preselected invocation's process-zero paired time
  difference by the actual number of affected calls, divide by the
  process-zero all-old forward time. Warn if the predicted increase
  exceeds the deployment margin. The old forward is additional information.
  There is no assumption that different sites have the same cost. Check
  how much error that approximation incurs. Exclude ONNX Runtime and
  GAT from *all* comparisons to this estimate, since their operator GPU
  events and synchronized forward clocks are different quantities.
  For reproducibility show signed and absolute deviation of the forecast
  from the two-process point ratio. The estimate is never clipped.

### A limit for any uniform decision within each PR

Let H be the number of clear slower workloads and B the number of clear
alternatives under the stated binary comparison. If a decision can supply
just one answer for this PR, then at least min(H, B) workload labels must
be missed or unnecessarily flagged, even if all outcomes were known.
With identical costs this follows by comparing the two possible answers.
A randomized common warning with probability p has expected error
(1−p)H + pB and cannot do better. Compute these lower bounds per PR and
sum. Also average error fractions within each PR, then equally over PRs
with any decided workloads. In a separate table require no lost gains
and report how many affected settings would still be missed by a uniform
decision. With no misses allowed, report how many gains must be flagged.
Changing the equal costs changes these tradeoffs. No test of significance
and no claim about feasibility of routing between implementations. The
bound concerns the consequences of extending **one** response to every
setting of a change. It does not penalize maintainers who investigate
before deciding.
