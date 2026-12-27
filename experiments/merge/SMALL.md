# Independent timing checks for the three questions

This is a compact, offline **subset** of the A100 study. The full release
also supplies the measurement code, source ledger, sampling, numerical
checks and failures, environment verification, all interventions and
all analysis tables. The checks here target the timing evidence. An
assertion failure or a checksum mismatch needs investigation.

## RQ1 — From development to held workloads

Run [recheck.py](recheck.py) followed by [check_retention.py](check_retention.py).
The [primary subset](PRIMARY.md) traces selected input IDs to the two
historical implementations. It includes the 451 original logs, the
eligibility ledger and the aggregate sensitivity results. The readers
recompute 206,088 paired measurements and use integer arithmetic for
the aggregate decisions. [check_width.py](check_width.py) takes that
verified ledger, re-enumerates every nonempty fixed-size subset for each
of the 39 later admissions, and certifies 48 upper bounds on performance
of average-only gates at fixed rejection costs. It does not select another
policy. The PRs and phase assignments are inputs to these calculations.

## RQ2 — From a known loss to a single-parameter contrast

[check_grid.py](check_grid.py) takes the later PRs with confirmed losses
from the verified input ledger, excludes the development inputs and pairs
each loss with the closest held gain by the frozen rule. It reconstructs
the joint settings without using the design tables. It splits lists
recursively, treats changes in list length as structural, keeps equal
shared widths for GatherElements, excludes excessive gather counts and
caps Tile output at 2^26 elements. Identical parameter maps run once
per PR per process. The 22 pairs in 10 PRs yield 100 positions, three
exclusions and 82 different settings. Of these, 43 extend the original menus.

The reader checks 30 raw logs. It uses recorded local pass/fail results
and requires all three processes. The ordinary median bounds use order
positions 11 and 21 of 31 paired observations. The simultaneous check
uses positions 5 and 27 in both comparisons with the parent, allowing
for both timing modes, three runs and both tails. Top-K uses direct
timing. J–M use graph replay. The script finds single-coordinate edges
from the actual parameter values, and two-dimensional faces as induced
cycles of four vertices inside each design. It checks one-step recoveries,
the deduplicated reversals and the interactions against two published
tables. It does not independently re-evaluate the secondary timers or
recompute tensor outputs. A diagnosis after a failure does not estimate
the discovery rate on new PRs.

## RQ3 — From one GroupNorm call to all calls

[check_trajectory.py](check_trajectory.py) reads the nine raw forward
logs for [Liger-Kernel #1112](https://github.com/linkedin/Liger-Kernel/pull/1112)
and the input manifest. It reconstructs the deployments from the recorded
site order and checks them against digests. It checks input identity
across timing groups, finite and numerical tests against parent and direct
execution, duplicate-parent agreement, graph replay determinism and the
stability filter. It works from recorded output statistics and hashes.
Classifier cases require agreement on the top prediction as well.
For the two batch-16 ResNet sizes the work was split into three groups
to fit in memory, each with its own paired parent and duplicate.

Each observation is a within-block percentage change relative to its own
parent. Use the median within a request, then the median of eleven
requests per process. Run 0 provides the screen. Runs 1 and 2 provide
independent checks, with both denominators. The reader rebuilds the ±1%
classifications for all 412 ordered Git prefixes and all 64 first/all
comparisons across two source pairs and two execution modes. It also checks
the two simultaneous analyses on the 22 validation requests, counting
both denominators. Their sign bounds assume independent requests with
a common median within a setting. Eager and graph timings answer different
questions. Crossing the margin at some prefix does not imply a permanent
gain, so the reader checks each position individually.

## Scope and attribution

Use Python 3.12 without optimization flags. No packages, network, model
weights or GPU are needed for these five commands. They share **no analysis
imports** with the main code. The local interactive pages include additional
summaries as a convenience. The five readers do not verify every value
in those pages. Open the full archive for those checks.

The checks condition on the recorded study and workload choices. The PR
denominators, added input grids and model placements overlap. Do not add
their counts. This study measures controlled forward executions on one
A100. Production serving latency is outside its scope. Kernel generation tools
are outside these comparisons. The [primary ledger](PRIMARY.md) includes
the attribution for the adapted benchmark records. Other workloads and
the Git revisions used are described in the full protocols.
