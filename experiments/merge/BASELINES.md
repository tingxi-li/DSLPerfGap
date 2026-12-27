# What if a different all-old capture had been the baseline?

This is an exploratory sensitivity check, designed after seeing some
full-forward screens and first confirmations. It has no effect on the label,
sampling, or admission in SITES.md and COHORT.md. No new GPU timings are used.
It addresses uncertainty in small purported model effects and the interpretation
of a failure to clear a threshold.

Use the seven full-forward panels with the exact common graph_report contract.
These 281 model settings include overlapping input recipes, changed scopes
of the same PR and repeated attention experiments with two code sources.
Never use them as independent PRs or as a prevalence denominator. Audit all
non-baseline variants including controls, then tabulate only the all-eligible
primary variant separately within each source and PR. For #63590 the default
and forced routes are different settings. #4733 remains diagnostic (see
DISPATCH.md). See FOLDS.md for overlap within some batches.

1. Require two valid confirmation folds and the fixed SITES.md A/A check.
   Report violations of the two conditions separately. Report the result also
   requiring the screening fold to pass the original numeric checks. Each
   primary interval and ratio must agree with the main graph analysis.
2. Recompute **every** paired block ratio with a different denominator.
   The second baseline is a separate CUDA Graph capture of the old pipeline
   in the same process. Use its time in the same randomized block.
   Do not divide two published summaries or subtract two medians. Keep all
   11 replays per request, six requests per fold and 6^6 resampling steps
   for the conditional percentile interval.
3. For margins of 0.5, 1 and 2 percentage points, distinguish a slowdown,
   a speedup, a result bounded inside the band, and uncertainty. "Inside"
   requires both fold intervals inside the band, including endpoints.
   Intervals straddling a boundary are unresolved. Also require agreement
   under **both** choices of baseline. The primary report retains the
   original single comparison with its A/A filter.
4. For the 1% band record whether the decision persists for *every* request
   median against both baselines in both held-out folds. Also remove each
   request in turn, within each fold, and repeat the interval calculation
   exactly with 5^5 resamples. Check worst endpoints across the 12
   omissions and both baselines together with the original intervals.
   Neither analysis treats batches sharing documents as independent.
5. Compare signs between first-only, the first quarter (where available),
   first half, last and all eligible sites. A reversal requires opposite
   **material** effects. Do not count a small negative estimate and a small
   positive estimate as a reversal. The scopes are nested in one model and
   no separate new model sample is inferred.

This audit addresses baseline, repeated capture, margin, and sensitivity to
individual inputs. It does not eliminate systematic timing bias, replace a
benchmark of an inference engine, or provide a simultaneous confidence level.
