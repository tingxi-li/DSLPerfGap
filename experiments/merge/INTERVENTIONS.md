# Can a localized intervention remove a loss without costing a gain?

Post hoc synthesis. We had already seen the primary measurements,
individual mechanism studies and detailed results before making this
comparison. It is an audit of the scope of those explanations. There
are no new PRs, model tests or GPU runs. No control or input is chosen
based on the new summaries. Keep all original results, including all
missing matches and the studies with no such control.

## Population

1. Record all 18 PRs with a primary loss, including original development
   evidence, replay status, and coverage by the first two model panels.
   The A extractions and early Git samples have different workload menus,
   including direct and adapted code. Give them separate evidence links
   and do not pool their diagnostic interventions with the later changes.
2. Use all ten later changes with losses and the 16 held cases of each.
   This is the population of the [input-crossing study](LATER_GRID.md).
   Keep the same historical PR, operator, sizes, flags, dtype, layout,
   index distribution specification and direct or replay mode when linking
   to a code intervention. Match specifications across studies. Do not
   assume the same random seed, executable, or addresses across studies.
   Within the diagnostic trial, require a fixed input and all arms recorded
   in the same timing blocks. All primary counterfactuals below use one
   invocation after the sweep. Direct for I, graph replay for J and K.
3. Eligibility requires a measured modification of the new implementation
   at fixed workload, retaining the operation contract, original parent
   and an independently timed parent duplicate. Do not count changing
   tensor values, layout, invocation context or replacing the entire
   candidate with its parent as a code intervention. In the matched
   analysis require an actual original workload. This leaves seven
   changes. [Packing](PACKING.md) and [Gather](LANES_EXEC.md) vary workloads.
   [Expert traces](DISPATCH_TRACE.md) change code on other inputs and
   permit reordering within an expert. None supplies a matched trial
   here. For Softmax the m=2048, n=2047 FP32 case is absent. Do not
   replace an absent case with its nearest neighbor.
4. Separately use the remaining workloads of each same diagnostic grid
   as a stress test. Exclude the development input, every matching held
   input (including those without a loss), and repeated parameter records.
   Keep the lowest index per parameter set. Do not treat extra configurations
   used in developing the diagnostics as a blind test. The studies vary
   greatly in size. Report each PR and intervention separately.

## Inventory of controls

Enumerate these 20 settings, including negative and composite controls.
Each comparison uses one fixed configuration for all of its measured
inputs. There is no per-input search for a better setting in a PR-wide
claim. The separate union of individual recoveries only tests existence.
In the table, the name identifies the literal arm in the raw log.

| Change | Arms | Meaning |
|---|---|---|
| [#28713](TOPK.md) | restore, sort | Restore bitonic threshold or raise row cutoff. The latter can affect more than one path between 513 and 1,024 columns. It is absent at some large widths. Exclude the separate appended-score experiment. |
| [#4012](GRANULE.md) | dense, zero_dense | Disable the new branch, or keep initialization and use dense writes. |
| [#4989](GRANULE.md) | w1, w4 | One or four items per thread in the new implementation. |
| [#11053](ROLLBACK.md) | fix, from_input, from_output | Actual later repair, or its input/output scheduling paths forced. These are based on the repair code. |
| [#46170](JOINT.md) | b32, b64, b128, b256, b512 | Change only the block size on the merged graph's moments node. |
| [#122970](SOFT.md) | small, generic, small_generic | Restore old block geometry, disable shared-memory dispatch, or both. |
| [#144679](SOFT.md) | warp1024, no_reg, both | Restore persistence limits, bypass register dispatch, or both. |

The controls can act as no-ops on parts of a menu. These inputs remain
in the comparison. Exclude parent changes and sham builds. A disabled
branch can be behaviorally equivalent to the parent for some inputs.
Restoring a schedule can affect several lower-level execution features.

## Decisions

Use screening run 0 only for context. Recalculate paired ratios and
differences in runs 1 and 2, from the 31 blocks per process. Check the
unmodified new/old point estimates against their study reports. Require
the original numerical checks and, in both confirmation processes, an A/A
median ratio in [1/1.05, 1.05] or an absolute median shift below 2 µs.

Compare the merge and intervention each to **both** parent timings.
Compare the intervention directly with the merge. Use the outer range of
the intervals over the required baselines and runs. For ordinary intervals
use the two-sided 95% limits for the sample median in the original
procedures. For a simultaneous sensitivity, bound both tails using exact
order statistics, counting all five contrasts, ratio and difference,
two processes and both tails, for every recorded candidate/input entry
before deduplication or any validity filtering. This is conditional on
independent paired blocks within a process. It does not correct prior
workload selection, correlation through time or the chosen case studies.

- A loss needs lower bound >1.20 and a gain needs upper bound <1/1.10.
  The parent-relative loss is cleared only when the new/parent lower
  bound was >1.20 and the control/parent upper bound is ≤1.20.
  For **recovery**, also require control/new upper bound <1/1.10.
  Record whether the time saved exceeds 2 µs using its paired bound.
- Retention requires the control still to give a gain. Count definite
  **forfeitures** only when the merge gave a gain, the control/parent
  lower bound exceeds 1/1.10, and the control/new lower bound exceeds
  1.10. Record the unresolved cases. An **introduced regression** requires
  merge/parent upper bound ≤1.20, control/parent lower bound >1.20 and
  control/new lower bound >1.10. A forfeiture need not be a regression.
- On matched workloads, label a recovery of a primary loss only if it
  was originally confirmed and replicates in the diagnostic comparison.
  Require an original and replicated gain analogously. Always show
  nonreplication and missing coverage. An intervention recovers *all*
  primary losses only if all are covered, reproduced and recovered with
  that single setting. A fixed setting preserves *all* primary gains
  only if all are covered, reproduced and retained. Report missing or
  empty gain menus separately. On extra inputs, apply the same paired
  decisions without conditioning on an original label.
- Do not call an intervention a general repair on the basis of this
  analysis. A measured time improvement on this A100 does not identify
  any hardware counter or prove a mechanism is unique. A decision on
  which workloads to protect needs deployment context.
