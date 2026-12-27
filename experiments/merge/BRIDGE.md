# What carried over from the original 32?

Post-hoc link to two earlier pilot panels. The panels predate the current
study. Their GPU clocks were not fixed. The corresponding raw logs are
separate historical inputs to the offline audit. Do not count them as
additional new measurements, add any pilot runs to the A100 hardware audit,
or pool the two sets of estimates. The locked measurements always determine
the main labels.

* Recover all 32 complete pilot PRs by membership in frame.csv. The two
  incomplete attempts are listed separately. Preserve the reasons why 15
  of the 32 are out of scope. Do not read their timing or correctness results.
  For the remaining 17, audit that name, index and development choice agree.
  Recompute each decision on the original 6 inputs under the original
  protocol using the original 21-pair data. Then compare the same 6 cases
  in the current data, and only then expand to the full published list.
  For each pass retain comparisons on 10 checked paired blocks. Reconstruct
  the historical old-path choice (eligible compiled comparator if available
  on every row, otherwise direct) only for this link. Use the fixed source
  comparator for the new 31-block runs throughout.
* Regenerate the distinct historical single-site model selection experiment
  under PROTOCOL.md. Re-use the pilot's readers and paired request intervals.
  Validate the selected candidates before inspecting the held-out results.
  No clock or threshold changes to the historical panel. The GPU recordings
  contain times, request identifiers and summaries, no model weights, images,
  raw text or document tokens. Keep this multi-candidate study distinct from
  a PR comparison. Repeated selections within the same models do not
  contribute independent changes to a PR rate.
