# Can one placement forecast a larger rollout?

Post hoc paired analysis of already collected and scheduled timings. The
screen and several first confirmations were visible. Additional contrasts
are explanatory. No new PRs or thresholds. Use every settings group with
at least three deployment scopes recorded under the SITES.md contract
in the following five panels, with no selection on effect, timing or
calibration: sites (19), lm_scope (150), attention_scope (24), kv_history
(24) and awq (28). Treat #4733 as diagnostic. The last two attention
measurements use overlapping models and different code. Keep them separate.
The forced and policy-controlled AWQ routes are separate.

* Reconstruct actual site identities from each capture plan. Verify that
  the prefixes are nested, that placements have equal size before comparing
  them and that the three passes use the same plans. Use the original
  correctness checks for every participating arm and the original 1% A/A
  criterion. Mark failures. Do not impute a zero effect for a failed test.
* Within one randomized block, change from the first site to the last
  and, where measured, to the middle. In attention move the first half to
  alternating layers. These are placement contrasts at the same count.
  Separately change from the first site to the first half, and from there
  to all eligible sites. Report the incremental time, the time per added
  site for nested scopes, and the difference as a percentage of all-old
  time. Compare the half rollout to k/n times the full effect at the same
  measured k and n. This residual is in percentage points of the baseline,
  without extrapolating the measurement noise of one site.
* Compute the differences directly from the 11 matched timing blocks in
  each request. Average neither ratios of unpaired averages nor effects of
  distinct PRs. Take within-request medians and use the same conditional
  request resampling as BASELINES.md on each held-out fold. Repeat with
  both captures of the all-old denominator. Report both fold estimates
  with the main baseline. For classification use the envelope of the four
  intervals with margins of ±1 and ±0.5 percentage points. This differs
  from a relative change compared with the smaller deployment.
* As a second, separate test, use only pass 0 to predict the percentage
  change at all sites. Use the median measured percentage change for
  the selected scope, scaled by the actual ratio n/k. Use first, last,
  middle when measured, first quarter when measured, first half, even
  sites if present, no change, the all-old duplicate scaled as if a
  first-site measurement (negative control for noise), and pass-0 all
  sites as a repeatability comparison. Report error in percentage points
  relative to held-out full deployment. Also report the worst error under
  either capture of the baseline in each of the three passes. Require a
  valid screen and 1% A/A calibration in all three passes to use the
  forecast. Show per-change results, including all 30 settings in each LM
  panel. Forecasting from the all-sites test uses a full rollout already.
  This comparison concerns the cost of drawing conclusions from partial
  rollouts, not wall-clock efficiency or measurement of production traffic.

All intervals are diagnostic for the recorded request folds, with neither
familywise inference nor independence across settings claimed.
