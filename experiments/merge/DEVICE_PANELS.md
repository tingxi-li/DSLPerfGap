# Additional replication keys for public benchmarks and nearby inputs

[The main device plan](DEVICES.md) applies to all four new tables.
Each row is a scheduled observation with a fixed input and clock. The
A100 label concerns that specific input and keeps its original thresholds.
The future GH200 and RTX 6000 Ada columns are deliberately blank, including
for failures. A blank is neither a gain nor a pass. Carry the revision pair,
URL, argument source, input index, primary flag and exact fingerprint
forward. The hash binds the phase as well as the descriptor. Recompute
in a new working copy from the same frozen input files before porting.
To join two phases of the same setting compare series, URL and index.

| Table | Distinct inputs or settings | Phases | Interpretation of admission and replay |
| --- | ---: | ---: | --- |
| device_framework | 900 | 2 | Both refer to the specified phase's single development gate on the 40 changes. Graph is primary. All held, additional published and stress cases are included. |
| device_neighbors | 2,455 | 2 | All 17 originally passed the paired gates. Replay asks if the fresh local public measurements pass again in this phase. |
| device_light | 408 | 3 | Admission needs the printed and local single-replay gates. Replay asks the same question with each local clock. Keep #1846 separate. |
| device_greedy | 30 | 7 | Admission is inapplicable. The fingerprint includes model files and the ordered document assignments in all three passes. Full is the primary endpoint. |

The operator studies contain overlapping PRs and workload descriptors.
A new phase, execution context or board does not supply another PR.
Include negative decisions and missing comparisons. Retain the primary
arm in [FRAMEWORK_EXEC](FRAMEWORK_EXEC.md), [NEIGHBORS](NEIGHBORS.md),
[LIGHT](LIGHT.md) and [GREEDY](GREEDY.md) even when a different phase
is faster. Use the two confirmation ratios and the raw per-input label.
The separate stability flag in the two-framework study is a sensitivity
check. Later studies require their own A/A check for main labels.

Regenerate with verification stage **device_panels**. The CSV files are
templates for future data alignment. The GPU wrappers and some native
bindings require a separate port for each target.
