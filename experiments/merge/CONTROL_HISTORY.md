# Audit trail for controls and preflights on the original A100

The [reader](control_history.py) checks the interrupted run and the
follow-up controls. It links saved digests after the diagnostics were
known. Keep all timing estimates in the main analyses. This reader
does not consume samples or recompute any speedup. It also does not
assign a cause to the [unobserved pair](BACKEND_RECORD.md).

* [Files](results/tables/control_files.csv) record the hash, seed and
  completeness of each log checked. All scripts referenced by their
  original digests must resolve. The inventory of completed time
  measurements excludes this directory.
* [Decoder preflights](results/tables/control_preflight.csv) match
  model, request, prefix, operator inputs and stock reference across
  M2b and M2c untimed checks. Compare both output hashes with the
  **parent** source at the corresponding observed thread settings.
  Also expose the first output/input differences in the crossed
  attention traces, zero-based. Unchanged packages can still select
  different launch dimensions.
* [Probe](results/tables/control_probe.csv) summarizes five requests
  by four direct/replay checks and eight layer traces. Link them to
  pass zero of the later intervention. The interrupted request has
  no recorded output, so a later pair with different logits only shows
  whether the effect can occur, not that it explains the original event.
  Retain all six inherited exclusions at the failed control even if
  the fixed study later gives equal outputs.
* [Mixed inputs](results/tables/control_mixtures.csv) link all U and U2
  untimed checks to the same run-zero resident set. Record differences
  in numerical flags at every stage. Do not impute failed measurements.

A replica made with the preparation utility omits the original attempts.
The isolated verifier reads attempts from beside its own results tree.
This avoids importing original failures into fresh measurements.
