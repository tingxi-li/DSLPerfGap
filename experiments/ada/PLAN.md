# RTX 6000 Ada replication at 675 MHz

The baseline is the A100 closeout and its RQ2 transfer study at
`c01e91f6fa420fbd8d82456286d7cc938f871fc7`. Use a separate source copy,
record failures and keep the original revision, seeds, warmups, orders,
checks, margins, ranks and workload indices. No clocks are set or reset here.

* A–F and I–M use the frozen device keys, with the original duplicate rule.
  Include all primary PRs in the ledger, including the withdrawal. Do not
  run llama.cpp #18930 or the rejected FlagGems #1174 reference. Check
  eligibility afresh on each device. Compare equal inputs on common eligible
  PRs with the A100 admission frozen, then report each device's own gate.
  Count each PR once. Missing or invalid comparisons have no gain/loss label.
* For the separate transfer study GPU 1 (UUID ending d62149b1) is the primary
  replica. GPUs 0, 2 and 3 provide separate repeatability checks. Each uses
  the archived plan and all 11 histories, including the repeated PR and
  negative control. Use the original main group of nine. Keep the original
  graph, test and coverage criteria, with 90% SM coverage equal to at least
  128 of 142 on Ada. Never select a replica by outcome or pool its samples.
* Keep all runs of one PR or model panel together on a single board. Use
  one CUDA-visible UUID per process and sample that physical board with
  NVML. The CUDA compute target is sm_89. At 675 MHz the observed memory
  frequency under CUDA load is 9501 MHz. The memory clock is not set by
  this experiment. Leave the desktop active and report contention or drift.
* Apply the same eligibility and numeric criteria to supplementary controls
  and downstream replay. Separate architecture-infeasible interventions and
  the items paused at the A100 closeout. Only device-derived quantities
  (e.g. physical SM count or launch capacity) are hardware-specific.
