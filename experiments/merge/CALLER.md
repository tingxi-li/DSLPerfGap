# Model call arguments, parked before GPU preflight

At the 2026-12-27 A100 checkpoint this is a **design only**. No call-menu preflight,
timing, decision, model-level conclusion or policy comparison has been run.
Do not mix these inputs with the measured 2,284 single-argument edits.
The design was prepared after observing those edits and the initial eight PRs'
model results. It is exploratory. The files here record a possible follow-up,
outside the completed analysis.

## Contents of the paused design

- `caller_calls.csv` expands 624 **planned** settings into 5,604 call records.
  Of those settings, 552 have results in the separate published deployment
  study. The remaining 72 had no model measurements at the pause. One SSD
  identity Tile remains in the ledger with an empty index because it launches
  no Tile kernel.
- `caller_grid.csv` reduces the active records to 685 distinct argument lists
  across the original 17 PRs. Inputs are synthetic, using the operator harnesses,
  shape, element width and relevant parameters. No real activations are replayed.
  GroupNorm uses flattened spatial lengths and the harness's affine parameters
  and epsilon. Gather uses int64 indices. Tile preserves integer storage widths.
- `caller_boundaries.csv` lists 120 one-axis pairs for 10 PRs. The lower value
  is a power of two of at least 2 and the higher value is below twice the lower
  value. Other operator arguments match.
- `caller_ranks.csv` and `caller_plan.csv` store a proposed uniform draw, alternating
  extremes, boundary pairs, previously unseen path proxies and greedy coverage
  of planned model settings. Ties in coverage use the total within-setting
  fraction of sites and then the argument key. Path and boundary rankings
  fill unassigned slots from alternating extremes. Unavailable boundary pairs
  on seven PRs do not constitute new evidence for that policy.
- CPU extraction, alignment against all 552 available deployment keys and
  construction of reference outputs for the 685 geometries completed before
  the pause. `caller_trial.py` and `caller_suite.py` are untested on GPU. No
  analysis protocol is claimed. `caller_protocol.sha256` is a snapshot of the
  parked inputs and code. It does not imply that the experiment took place.
