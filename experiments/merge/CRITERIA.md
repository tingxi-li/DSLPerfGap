# Sensitivity to the definition of a regression

An exploratory extension of the earlier [threshold analysis](COHORT.md),
made after observing the A–L results, the earlier [alert comparison](ALERTS.md)
through L and two M runs. Several paired changes are near the 2 μs cutoff.
Apply common thresholds to the same original review inventory to show how
the absolute requirement affects the count across groups, including all
unfavorable results. There are no new measurements. The primary 20 percent
rule and the additional 2 μs rule stay unchanged.

* Keep each original gate, separately requiring the gate on all three
  processes as a stability check. Report A–F and I–M separately.
  Count the duplicated A/E URL once, retaining A, in common summaries.
* On each individual held input use the smaller of two lower confidence
  limits on the paired ratio and on the paired absolute difference.
  Require **both** limits strictly above their respective thresholds
  on the **same** input. At PR level take the union over all such inputs.
  The ratio cutoffs are 1.10, 1.20, 1.50, 2.00. Absolute cutoffs are none,
  2, 5, 10, 20 μs. Report the number with at least one such loss, not
  only the size of an extreme. Include the number of repositories and
  counts by URL. Thresholds are not confidence adjustments.
* Include a diagnostic upper count allowing two different inputs to pass
  the two requirements. Any excess is caused by comparing incompatible
  maxima. Never use this diagnostic to classify a PR.
* Recover E's absolute lower limits from the original native measurements.
  Cross-check relative-only and additional 2 μs decisions against each
  PR's primary record and each selected input. Rows from A that use
  extracted implementations keep that identity. No classification of
  auxiliary timings or additional models enters these tables.
