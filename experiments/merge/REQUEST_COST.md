# Does a short prefix predict the direction of a longer request?

Secondary evaluation on [the four-network request study](REQUEST.md). Set
this analysis after choosing the models and seeing the earlier operator,
single-forward, prompt and mixture measurements and two commissioning
runs. No production timing file of the request study exists at design.
One PR (#16828), no change to the earlier estimands. Plans and inputs
for the device runs are unchanged. Keep every setting.

## Prediction at a fixed target

The target is cumulative GPU event time from an empty cache through
prefill and **32 subsequent one-token forwards**. Main panel uses the
same document tokens on both paths with graphs. Report greedy graphs and
matched-token eager results separately. Use only measurements in the
first process at or before the chosen checkpoint to make the prediction.
Use the two other processes on disjoint documents to score it.

Let P be the prefill latency including the argmax, T(h) the cumulative
latency through h additional steps on this same run and D(h) = T(h) - P.
At h = 1, 2, 4, 8 and 16 compare three estimates.

- Retain the relative change in T(h).
- Retain the relative change in D(h) alone.
- Assume the subsequent average step cost stays constant. For each arm
  predict P + 32 D(h)/h and take the paired ratio of these predictions.

At h = 0 retain the prefill ratio alone. At h = 32 retain the directly
observed ratio in the first process as a reference. Make all ratios
within paired block. Reduce to a median per request then a median over
the six requests as in the main study. Use a fixed prediction of no
change as a null reference. Do not calibrate or select a rule or prompt
from the predictions. The primary comparison is at h = 1, against the
two alternatives with the same measurements.

## Denominator and interpretation

Require numerical eligibility of all three arms across all 18 requests
within a setting, with a stable duplicate parent at the **held-out
target** under the original 1% criterion. Use this identical denominator
for all predictors. Keep original findings even where the stricter
screen validity check removes a setting here. For each forecast report
the screen duplicate-parent estimate under the same rule. Also evaluate
a conservative refusal to issue a forecast when this estimate differs by
1% or more from its reference. This refusal changes coverage. Report the
count alongside error. Invalid attempts do not gain coverage.

Score absolute error in percentage points against the mean of the two
held-out median ratios. Separate confirmed losses and gains under
REQUEST.md. Report number and direction of these effects recovered by
forecasts outside ±1%. Include false warnings only when both held-out
intervals are entirely inside the ±1% band or on the gain side. A warning
on an unresolved setting is reported separately. No PR-level statistical
inference from these correlated model and length settings.

Charge the sum of cumulative event times through h at screen for all
replays and all three arms, even if a forecast is withdrawn. Report as a
fraction of that setting's full h = 32 cost. These checkpoints are read
off a complete experiment. Costs omit correctness, setup, host overhead,
and possible changes from stopping early. Do not call this a measured
shorter benchmark, a validated selector, or an online policy.
