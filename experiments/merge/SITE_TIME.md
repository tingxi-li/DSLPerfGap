# Call-site policies with the same time limits

Exploratory analysis after inspecting SITES.md including the two-signature
prediction errors. In that comparison, ranking by frequency times elements
was more accurate but took more calibration time than two uniform draws.
Keep the full 19 settings, 175 operator signatures, rankings and independent
outcomes. Do not reuse the validation timings to prioritize inputs.

* Replay the measured cost of the six pass-0 requests at each selected
  signature. This includes the three interleaved arms, queue priming and
  input preparation for each timing interval. It excludes validations
  and tracing the real model. Compare calibration alone and calibration
  plus the measured warmup and graph capture for each signature. Neither
  is the cost of running an entire test job. Reordering can change costs.
* Impose a common budget per setting, independently of the cost of each
  policy. Use 0.25, 0.5, 1, 2 and 5 seconds. Repeat with a cap of two
  distinct signatures and with five. Also evaluate both caps with no
  time limit for replication of SITES.md. Stop if the available time
  is exhausted, without skipping an earlier, possibly expensive test.
  Charge all started work including work finished too late. Use only
  completed-on-time signatures and do not stop on alarms, as the goal
  is to predict the net change. Quantize each recorded cost once to the
  nearest nanosecond.
* Compute the exact uniform comparator by combinations. Every specified
  set S of the first s signatures has probability 1 / binom(n,s). When
  s < min(n,cap), the next signature is uniform over the remainder. With
  positive costs, it suffices to know the sum of S and the next cost to
  decide whether S is the terminal completed set. Include empty sets.
  Use absolute prediction error per subset, then average over draws.
* Retain separate costs for attempted work and completed work. Evaluate
  the same additive forecast as in SITES.md in microseconds and convert
  error to percentage points using the validation all-old forward time.
  This normalization is retrospective and cannot guide selection.
  Separately measure the sign of the estimated absolute time difference
  for material effects, and recall of an alarm on a confirmed slow
  signature. A null prediction is a miss for a material sign.
* For model signs also require the second old baseline (BASELINES.md).
  Show both preparations and equal settings within model, equal models
  within PR and equal PRs. For local detection use the isolated threshold
  on the original comparator. Check all non-timed results against the
  pre-existing equal-count tables. A strict cap and a cost overrun
  probability describe different aspects of a test suite. These are
  observed-order cost replays on a few fixed PRs, not a new policy test
  with calibrated future runtime, or an estimate of real CI duration.
