# Historical index control

In addition to BRIDGE.md, retain the two earlier locality runs for the
frequency intervention that kept the set of rows fixed. This is a
post-hoc, operator-only supplement. The old runs predate the locked
protocol. Keep them out of PR counts, full-model results and the clock
audit. Use the historical model_report.locality reader to recompute every
entry. Neither training workloads nor different compiler versions are
part of the study.

* Verify all runner file hashes, request counts and exact checks against
  the raw history. For each model the four-source lookup uses 24 documents
  in 6 groups. The two one-source lookups use the first document in each
  group. IDs are also checked against recorded selection requests.
* Use 19 single replays with the immediate or 256 MiB buffer preparation
  and 13 timing intervals of eight replays as a sensitivity. Preserving
  the referenced set while equalizing frequencies also changes the exact
  access order. Compare permuted and balanced inputs at fixed distinct
  count. The remap only permutes the indices in these earlier controls.
  The locked INDEX.md relabel variant also permutes the weight rows to
  keep the lookup result identical.
