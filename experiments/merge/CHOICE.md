# Does the same speed gate travel from a real tensor to a model?

Exploratory use of LM.md designed after the screening measurements and part
of the first confirmation pass. Do not infer performance differences across
different PRs by dividing their raw times. Within each of the five changes
compare the old and new code, with the exact same recorded requests in
each candidate measurement. Report #4733 separately as a diagnostic only.

* A decision opportunity fixes one PR, model, batch size and request stage.
  Selection is binary, old or new. Compare with the historical five-candidate
  single-site experiment in BRIDGE.md only qualitatively. The cases are
  correlated. Report 30 settings separately for each change.
* Use only pass 0 for selection. Require the original pair checks in the
  six requests at the measurement level used. Test the real middle-site
  input after a buffer sweep, after an immediate repeat, its enclosing
  computation, a full forward with the middle site changed, and the
  full forward with all eligible sites changed. Retain measured wall and
  construction times separately. A/A captures are part of these costs.
  No share of shared input capture, model loading or process startup is
  assigned. Candidate counts differ across levels. This is a comparison
  of gate decisions, not equal amounts of computation.
* Apply the **same** 1.10 speed threshold to each. Also report faster
  than old, and more than 1% lower latency. Keep old on ties. Diagnose
  separately a first-order additive estimate for switching all sites.
  Multiply one real isolated latency difference by the actual number of
  eligible sites, divide by the pass-0 all-old forward time, compare with
  -1%. This one needs the old model time and is not a free point of
  comparison. Evaluate it only for the all-site target.
* After selection, evaluate BOTH the corresponding single-site deployment
  and replacing all eligible sites on the two held-out passes. Keep the
  numeric failures. Use the A/A, margin and second-baseline rules of
  BASELINES.md. Also report how many local gains satisfy the same
  confirmation test as the RQ1 analysis (conditional request intervals).
  Descriptive table by PR, never a joint population-level test or pooled
  rate. A measurement inside a band does not exclude smaller changes.
* Distinguish incorrect choices from missed benefits. A switch that
  reproducibly costs >1% counts as a loss. Keeping old when switching
  saves >1% counts as a missed improvement. An interval on a boundary is
  inconclusive unless it is wholly inside the band. Counts are conditional
  on measured requests, levels, workloads and availability.
