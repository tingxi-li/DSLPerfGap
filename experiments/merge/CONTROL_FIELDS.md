# Duplicate-parent reporting correction

On 2026-12-26 at 20:03 UTC a synthetic test supplied identical parent
and duplicate timings and a faster replacement. The draft greedy analysis
misclassified that stable model control as unstable. The duplicate
divided by the parent and the replacement divided by the duplicate had
shared a field name. This affected the value read by the draft model
reader and a diagnostic copied to the neighborhood and LightLLM tables.
The duplicate accept/reject flag of the latter two analyses had already
been computed before the overwrite. Their classification logic did not
depend on the overwritten field.

At discovery, the one-argument neighborhood sweep was in its second
pass. None of the neighborhood summaries were complete. Neither LightLLM
study had started its GPU preflight. No input, comparison, exclusion,
clock, ordering, tolerance or measurement method changed.

* **control_ratio** and **control_delta** now always compare the
  duplicate parent to the parent. The per-process fields **aa0**,
  **aa1** and **aa2** in the input summaries read this ratio.
* **old_ratio** and **old_delta** compare the new version to the parent.
  **aa_ratio** and **aa_delta** compare the new version to the duplicate
  in these three analyses.
* Independent readers recalculate the duplicate comparisons from each
  block. Synthetic tests check that an improvement can coexist with
  identical controls.

The original analysis files remain under
[neighbors_controls_v1](provenance/neighbors_controls_v1)
and [light_controls_v1](provenance/light_controls_v1).
The new and old digests are both checked in the full audit. The
original timing protocol manifests remain intact.
