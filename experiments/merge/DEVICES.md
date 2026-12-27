# Preparing an independent device replication

The results are A100 only. Empty GH200 and RTX 6000 Ada fields mean no
measurement. Do not fill them from another experiment or scale by a nominal
hardware peak. The tables use the original A–F source IDs and public
workload labels and the seven common full-model panels. Later case-specific
controls are outside this common template. None of these added columns enter
any outcome calculation for the present study.

* Each kernel key uses the cohort, task, canonical PR URL, the original row
  number and the full argument record (including its label). The SHA-256
  workload fingerprint helps locate drift. This keeps the duplicate PR
  audit and the four repeated rows of #588 visible. For B–F the exact
  before/after revisions are in the relevant study frame. A uses a release
  extraction. Maintain the parent definition on later machines. Replicate
  the full planned grid, record failures, include no unsupported timings
  and restrict direct outcome comparisons to complete common comparisons.
  Keep any additional architecture-only tasks separate.
* Study two estimands. First freeze the A100 gate for the PR and ask
  whether the identical held-out row still exhibits the gain or loss.
  Then apply the new device's own developer gate on the fixed developer
  workloads. Report transitions in eligibility and outcome separately.
  Never carry a pass through a numeric failure or replace an unavailable
  PR. Do not condition the replication solely on known A100 regressions.
* Model keys include study (to distinguish the two attention implementations),
  PR, model, workload coordinates and scope. Use the same weights, request
  selections, placement, hardware-independent source and precision. Track
  each device's all-old comparison and independent A/A controls separately.
  The model template exports the primary all-sites result, using agreement
  of both baselines at ±1%. Keep invalid, unstable, unresolved and inside
  distinct. Preserve default versus forced execution paths as separate rows.
* Lock and log supported clocks for that board. Record driver, runtime, host,
  build flags and native target. Keep software matched within each before/after
  comparison. Validate required formats, shared memory, resource usage and
  kernel dispatch eligibility again. Build a private cache per board. The
  current runner and some native builds explicitly target A100 sm80 (including
  CUB, bitsandbytes, the W8A8 wrapper, build probes and CI tests). Changing
  only the environment variable does not port them. A port or missing feature
  should be documented alongside each affected result.
* Keep separate raw data and revision ledgers. Compare dimensionless ratios
  within each board, never absolute time against the previous GPU's parent.
  Use the same PR as a repeated measure. Further devices do not increase the
  number of independent PRs.
