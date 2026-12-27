# Which GPU implementation landed?

This is a retrospective sensitivity analysis. No timing was collected
from these alternative revisions. The unit of study remains a landed
before/after pair. All counts are conditional on the
[historical sample](FRAMEWORKS.md), its standalone bindings and its
[correctness and timing gates](FRAMEWORK_EXEC.md).

Use the parent of the actual first-parent landing and the landing as
the measured pair. For each of the 40 changes, independently extract the
old binding at the unique merge base of that parent and the recorded PR
head. Extract the new binding at that head. Also try the API base as an
alternative old version. These are retrospective snapshots. They cannot
identify the commit at which an author ran a benchmark, the content of CI,
or exactly what the reviewer saw.

## Audit

- The 40 landing commits have one parent each. All 12 OneFlow API bases
  match the actual parent. None of the 28 Paddle bases do. The Git merge
  base also differs from the reported API base for 12 Paddle changes.
- Re-extract 200 bindings in five roles, including the 80 measured ones.
  Require every measured source and full input digest to match its
  archived build manifest. Compare every file actually read by the
  extractor, including selected headers. Record Git blob IDs from the
  tree and verify them against bytes. Check type lists, linked
  dependencies and generated translation units. This covers the bound
  paths only. Full upstream packages and unbound options are out of scope.
- Relative to the common-ancestor/PR-tip pair, both original file lists
  agree byte-for-byte on 35 changes. The differing five are Paddle
  [#32396](https://github.com/PaddlePaddle/Paddle/pull/32396),
  [#38992](https://github.com/PaddlePaddle/Paddle/pull/38992),
  [#39167](https://github.com/PaddlePaddle/Paddle/pull/39167),
  [#50362](https://github.com/PaddlePaddle/Paddle/pull/50362) and
  [#51131](https://github.com/PaddlePaddle/Paddle/pull/51131).
  Using the API base yields the same exclusion set.
- Only the first two have different generated source. Recompile each
  differing side, including a clean temporal control at the measured
  revision, using the pinned SM80 compiler, host, flags and dependencies.
  The clean builds reproduce every host text section and every GPU text
  section of the measured libraries. Match device sections by cubin and
  symbol, with a separate check of the ordered section list. No GPU
  execution or counters are needed.
- In #32396 a write guard uses `element_count` on the PR branch and
  `effective_element_count` in the measured pair. **Both** measured
  sides contain the additional batch check. GPU text differs for 11 of
  28 old symbols and 11 of 13 new ones. Do not transfer this PR's timings
  to the alternate snapshots. In #38992 preprocessor and whitespace
  differences in the new unit yield identical host and all 65 device text
  sections. This does not establish runtime equivalence in other contexts.

## Exclusion analysis

The [recomputed counts](results/tables/fw_lineage_panels.csv) retain
the same original measurements for each admitted change. Compare
the simulated developer input, the [paired public criterion](FW_EVIDENCE.md)
and the stricter per-example version in separate rows. Each cell shows
confirmed changes over admitted changes using CUDA graph replay.

| Required correspondence | Developer input | Public, paired | Every public example |
|---|---:|---:|---:|
| Actual landing | 8/22 | 5/8 | 3/6 |
| Both generated units identical | 8/20 | 5/7 | 3/5 |
| All files read by both bindings identical | 8/18 | 5/6 | 3/4 |

The strict file exclusion removes two changes passing every public
example, #32396 and #51131. It retains all original counterexamples and
changes the denominators. These overlapping rows measure sensitivity to
selection. They do not supply independent replications or a new rate
estimate. Neither category certifies performance in the full framework.
Keep #32396 in analyses of the actual landing, including neighborhood
and model tests, and qualify transfers to the PR head.

## Reproduction

```bash
python -m experiments.merge.verify --stage lineage
python -m unittest experiments.merge.test_fw_lineage
```

The CPU-only path checks stored digests and the joins to raw decisions.
It cannot independently recover Git objects from hashes. To repeat source
collection use the original CUDA build environment and the two non-shallow
clones named in [framework_frame.py](framework_frame.py). Fetch any missing
recorded PR heads into the object stores, for example using
`git fetch origin refs/pull/32396/head` in the Paddle repository. Ensure
the [recorded IDs](framework_records.csv) are available. The original
three measured libraries must still match [their hashes](results/framework_builds.csv).
This optional command writes to a fresh directory, leaves the benchmark
cache intact and never loads or executes a rebuilt binary.

```bash
CUDA_VISIBLE_DEVICES="" python -m experiments.merge.fw_lineage --collect /tmp/new-lineage
```

Compare [sources](fw_lineage_sources.csv), [objects](fw_lineage_objects.csv)
and [code sections](fw_lineage_sections.csv). Compare host and GPU text
digests for clean builds. Whole-library hashes may vary across rebuilds.
See [change-level outcomes](results/tables/fw_lineage_changes.csv) and
[matched executable code](results/tables/fw_lineage_compiled.csv).
