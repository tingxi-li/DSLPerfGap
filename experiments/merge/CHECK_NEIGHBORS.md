# Verifying proximity and budget results

With Python 3.12 in the extracted directory or a checkout containing the
raw logs and output tables, run

```bash
python3 -I -S experiments/merge/check_neighbors.py
python3 -I -S experiments/merge/check_author_orders.py
python3 -I -S experiments/merge/check_balanced.py
```

All three readers run in isolated mode, without site packages. The first checks
the input descriptors, randomized sequence, preflights, timing blocks,
one GPU and software configuration, numerical flags, printed examples,
point and simultaneous decisions, panel retention, the two ends of each
direct reversal, all budget policies and their aggregate values. The second checks the simultaneous bounds,
then follows all 408 public-first jobs from the raw events through the
matched replays, clock limits, costs, eligibility and decisions.

The third reader takes the audited edited-input labels as given,
recomputes the 272 earlier paired tests from the original measurements,
and recalculates the [equal-count comparison](BALANCED.md). It checks
the probability of reaching each position without an alarm. For each
panel it enumerates all binary PR outcomes to obtain the exact count
distribution. This checks the independent conditional-on-alarm-count
and convolution calculations in the main analysis.

* The check starts from the membership of the 17 changes as recorded
  in neighbors_origins.csv. The separate check_augment.py reader in
  the main archive verifies that earlier gate. This reader does not
  infer or reassess claims in historical PR text or images.
* Earlier experiment index and this experiment's index differ. The
  first is the index field of neighbors_origins.csv and the prior_index
  field of neighbors_grid.csv. The second is index in the grid. The
  latter is used for the files under results/neighbors, the schedule
  and the targets of edits. The two indices coincide only incidentally.
* The audit computes rational ratios on the six-decimal timer grid and
  uses the exact bootstrap distribution of the median rank. Its 11th
  and 21st order statistics match the percentile endpoints obtained
  with the reused 10,000 resamples. Two-sided simultaneous limits use
  the 3rd and 29th order statistics. The primary analysis deliberately
  uses each PR once even if many different edits verify the same loss.
* Replay uses durations of the full input checks, including any setup
  in the original function. It excludes clearing memory outside the
  input timer. Overruns consume time but never trigger an in-budget
  alarm. Aggregate random ranges apply to one independent random order
  per PR on exactly this menu. They are quantiles of a sum of Bernoulli
  variables with the per-PR discovery probabilities. Count thresholds
  use exact permutation probabilities. Time limits use a simulated
  distribution and its Monte Carlo error.
* The reader does not re-execute CUDA or verify the correctness of
  every golden output from tensors. It inspects the checks recorded
  in each process. Likewise code identifiers and telemetry are evidence
  retained during measurement, without remote attestation.
* The compressed log for a given PR and trial stores an environment row,
  a configuration, a sequence of open and close input records enclosing
  checks and timing, a completion record and the session footer. Costs
  are in seconds. Paired observations are in microseconds. Under each
  timing mode, all three arms have the same block index. The aa arm
  invokes the parent implementation again.

In the full archive the main Python analysis is a separate implementation.
It also checks the build manifests and launch data and regenerates the
ordered inputs from the original source grids. Use

```bash
python -m experiments.merge.verify --stage author balanced --jobs 4
python -m unittest experiments.merge.test_balanced
python -m unittest experiments.merge.test_neighbors experiments.merge.test_neighbors_report
python -m unittest experiments.merge.test_neighbors_limits experiments.merge.test_author_plan experiments.merge.test_author_report
```

## Preflight parser amendment

On 2026-12-26 at 20:39 UTC the first independent parse of all completed
records stopped on an overly broad assertion about preflight events.
The [draft reader](provenance/neighbors_verify_v1/check_neighbors.py)
assumed four numerical checks in every preflight. The ONNX Runtime and
Paddle untimed preflights record the initial and captured checks, then
return before either timing mode. The other preflights also perform
the graph and direct checks. All timed records require all four checks.
The corrected reader requires each frame's exact multiset of stages as
well as intact inputs and any recorded guards. It reproduced all 1,360
per-PR budget decisions and 160 summary rows. No timing, numerical
criterion, failure status or classification changed.
