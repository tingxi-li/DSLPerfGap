# Denominators for linking operator and model results

Post-hoc descriptive views after all 281 settings in TRANSFER.md.
The original 14 panels, including the diagnostic and both attention
implementations, remain available in full. No new selection or measurement
is part of this analysis.

* **all** includes the 281 settings. **distinct** keeps the attention
  Git implementation in place of its extraction and removes the #4733
  diagnostic. **released_attention** repeats distinct with the opposite
  attention source. This protects against the double counting of identical
  model prompts for one PR. It does not make settings within one PR, or
  the same prompts on different PRs, independent.
* Within distinct, separate changes admitted by the developer screen in
  A/B/C/E from those which did not pass. Also separate those with confirmed
  loss on other tested inputs. Preserve the distinction between the
  source of the historical test and the source of the model implementation.
  Changes were chosen to illustrate problems or provide controls. Neither
  the apparent agreement of alarms nor apparently safe settings estimate
  predictive accuracy on other PRs.
* Show the exclusions at every view. For eligible settings cross-tabulate
  local versus full and single versus full, include no-change bands and
  uncertainty and keep counts of distinct PRs supporting each cell.
  Also evaluate the two sensitivity rules from TRANSFER.md separately.
  **local** covers the one preselected invocation, **one** its complete
  forward, **full** switching every eligible invocation. A change below
  a local decision threshold is not an equivalence test.
* The local large-effect denominator includes single-invocation models.
  Accumulation and single-to-all reversal require multiple active
  invocations. Report denominators for that subset separately. Count each
  change at most once per phenomenon per view. A PR may show several
  phenomena, even on one and the same workload.
