"""Build a deterministic analysis archive. Weights and third-party source trees stay separate."""
import argparse
import csv
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile,ZipInfo,ZIP_DEFLATED

from .audit import protocols,source as recorded_source
from .build import HERE,RESULTS
from .prepare import ROOT,sources
from .stats import data

SUBSET={"check_dispatch","check_lineage","check_native","check_replication","ci_pitch",
        "ci_router","cohort","dispatch","history","initial_native","lineage","native",
        "oracle","preflight","router_checks"}
PORTABLE=(
    "analysis/merge_rq_zh.md","work/a100-findings.pdf","work/rq-workloads.html",
    "work/rq-reversals.pdf","work/rq-mechanisms.pdf",
    "work/consumer-coverage.pdf","work/segment-layout.pdf","analysis/merge_sparse_zh.md","work/sparse-study.pdf",
    "analysis/merge_neighbors_zh.md","work/neighbors-study.pdf","work/merge-review.html","work/published-models.pdf","work/coat-layout.pdf","work/nf4-execution.pdf","work/dispatch-controls.pdf",
    "analysis/merge_digest_zh.md","work/merge-digest.pdf","work/groupnorm-sites.pdf","work/groupnorm-controls.pdf",
    "analysis/merge_findings_en.md","work/merge-findings.pdf","work/merge-augmentation.pdf","work/merge-panel.html","work/tile-study.pdf","work/nms-study.pdf","work/nms-boundary.pdf","work/gather-controls.pdf",
    "analysis/merge_brief_zh.md","work/merge-brief.pdf",
    "analysis/merge_framework_zh.md","work/framework-study.pdf",
    "analysis/merge_topk_zh.md","work/topk-case.pdf","work/topk-limits.pdf","work/topk-resource.pdf",
    "analysis/merge_study_zh.md","work/merge-study.pdf","work/merge-explorer.html","work/model-impact.html",
)
DEFAULT=ROOT/"work"/"merge-audit.zip"
A100_SNAPSHOT=ROOT/"work"/"merge-a100.zip"
TIMINGS=ROOT/"work"/"merge-timing.zip"
EVIDENCE=ROOT/"work"/"merge-evidence.zip"
NMS=ROOT/"work"/"nms-evidence.zip"
FRAMEWORK=ROOT/"work"/"framework-evidence.zip"
LIMITS=ROOT/"work"/"topk-evidence.zip"
NEIGHBORS=ROOT/"work"/"neighbors-evidence.zip"
SPARSE=ROOT/"work"/"sparse-evidence.zip"
BOARDS=ROOT/"work"/"device-templates.zip"
FRAMEWORK_PARTS={"framework":15,"burst":15,"properties":15,"geometry":6,"fw_dispatch":9}


def original_neighbors_files():
    for name in ("check_neighbors.py","CHECK_NEIGHBORS.md","NEIGHBORS.md","NEIGHBORS_BUDGET.md",
                 "FW_EVIDENCE.md","REVIEW_EVIDENCE.md","review_pairs.csv","fw_public_numbers.csv",
                 "framework_grid.csv","neighbors.py","neighbors_design.py","neighbors_budget_design.py",
                 "neighbors_suite.py","test_neighbors.py","neighbors_origins.csv","neighbors_grid.csv",
                 "neighbors_edits.csv","neighbors_order.csv","neighbors_design_protocol.sha256",
                 "neighbors_timing_protocol.sha256","neighbors_readers_protocol.sha256",
                 "neighbors_report.py","neighbors_budget.py","test_neighbors_report.py",
                 "NEIGHBORS_LIMITS.md","neighbors_limits.py","test_neighbors_limits.py","neighbors_limits_protocol.sha256"):
        yield HERE/name
    for name in ("AUTHOR_ORDERS.md","author_order_plan.csv","author_order_design.py","author_orders.py",
                 "author_trial.py","author_report.py","author_orders_protocol.sha256","author_reader_protocol.sha256",
                 "test_author_plan.py","test_author_report.py","check_author_orders.py"):
        yield HERE/name
    for path in sorted((RESULTS/"tables").glob("author_*.csv")):
        yield path
    for table in ("augment_panels","review_panels","fw_published_panels"):
        yield RESULTS/"tables"/(table+".csv")
    for path in sorted((RESULTS/"tables").glob("neighbors_*.csv")):
        yield path
    yield HERE/"NEIGHBORS_PREFLIGHT.md"
    yield HERE/"neighbors_verify_protocol.sha256"
    for name in ("CONTROL_FIELDS.md","control_fields_protocol.sha256","light_decisions.py","check_light.py",
                 "provenance/light_controls_v1/light_decisions.py","provenance/light_controls_v1/check_light.py"):
        yield HERE/name
    for path in sorted((HERE/"attempts/neighbors_guard").glob("*")):
        yield path
    for path in sorted((HERE/"provenance").glob("neighbors*/*")):
        if path.is_file():
            yield path
    for stage,n in ((HERE/"attempts/neighbors_preflight",17),(RESULTS/"neighbors",51),(RESULTS/"author_orders",408)):
        jobs=sorted(stage.glob("*.jsonl.gz"))
        assert len(jobs)==n
        for path in jobs:
            assert data(path)[-2]["kind"]=="complete"
            yield path
    for name in ("work/neighbors-study.pdf","analysis/merge_neighbors_zh.md"):
        yield ROOT/name
    for path in sorted((ROOT/"analysis/merge/figures").glob("neighbors-*.svg")):
        yield path


def neighbors_files():
    from .audit import source
    include=set(original_neighbors_files())
    include.add(ROOT/"work/merge-review.html")
    include.update(HERE/n for n in ("TOPK_GUARD.md","topk_guard.py","topk_guard_report.py","topk_guard_protocol.sha256",
                                     "check_topk_guard.py","test_topk_guard.py"))
    include.update((RESULTS/"tables/topk_guard.csv",RESULTS/"topk_guard/40941.jsonl.gz"))
    for name,h in data(RESULTS/"topk_guard/40941.jsonl.gz")[0]["digest"].items():
        location=source(name,h)
        assert location,name
        include.add(location)
    include.add(ROOT/"work/dispatch-controls.pdf")
    include.add(ROOT/"work/consumer-coverage.pdf")
    include.update(HERE/n for n in ("PUBLISHED_ESTIMATES.md","CONSUMER_UNIFORM.md"))
    include.update(RESULTS/"tables"/(n+".csv") for n in ("published_estimates","consumer_uniform_changes","consumer_uniform_panels"))
    include.update(HERE/n for n in ("CONSUMER_COVERAGE.md","CONSUMER_WARNINGS.md","consumer_coverage.py",
                                     "consumer_warnings.py","check_consumer_coverage.py",
                                     "check_consumer_warnings.py","UNFLAGGED.md"))
    include.update(RESULTS/"tables"/(n+".csv") for n in ("consumer_changes","consumer_settings","consumer_groups",
                                                          "consumer_draws","consumer_warnings_prs","consumer_warnings_policies",
                                                          "unflagged_settings"))
    for pattern in ("unit_dispatch*.py","unit_dispatch_*.csv","unit_dispatch*protocol.sha256",
                    "provenance/unit_dispatch*/*","rms_model*.py","rms_model*protocol.sha256",
                    "provenance/rms_model*/*","triplets*.py","triplets_*.csv","triplets*protocol.sha256",
                    "provenance/triplets*/*"):
        include.update(p for p in HERE.glob(pattern) if p.is_file())
    include.update(HERE/name for name in ("UNIT_DISPATCH.md","check_unit_dispatch.py","test_unit_dispatch.py"))
    include.update(HERE/name for name in ("RMS_MODELS.md","check_rms_model.py","test_rms_model.py"))
    include.update((RESULTS/"tables").glob("rms_model_*.csv"))
    include.update(HERE/name for name in ("TRIPLETS.md","check_triplets.py","test_triplets.py"))
    include.update((RESULTS/"tables").glob("triplets_*.csv"))
    include.update(RESULTS/name for name in ("framework_builds.csv","unit_dispatch_builds.csv","unit_dispatch_sections.csv"))
    include.update((RESULTS/"tables").glob("unit_dispatch_*.csv"))
    for folder,n in ((RESULTS/"unit_dispatch",6),(HERE/"attempts/unit_dispatch_preflight",2),
                     (RESULTS/"rms_model",6),(HERE/"attempts/rms_model_preflight",2),
                     (RESULTS/"triplets",66),(HERE/"attempts/triplets_preflight",22)):
        samples=sorted(folder.glob("*.jsonl.gz"))
        assert len(samples)==n
        include.update(samples)
        for sample in samples:
            for name,h in data(sample)[0]["digest"].items():
                where=source(name,h)
                assert where,name
                include.add(where)
    for name in ("BALANCED.md","balanced.py","test_balanced.py","check_balanced.py",
                 "balanced_design_protocol.sha256","balanced_analysis_protocol.sha256"):
        include.add(HERE/name)
    include.update((RESULTS/"tables").glob("balanced_*.csv"))
    include.add(RESULTS/"tables"/"augment_inputs.csv")
    # The first 16 held workloads share log files with other experiments.
    for folder,globs in (("ggml",("10441",)),("ort",("ort",)),("aten",("46170","122970")),
                         ("lanes",("103314","115013","125362")),("framework",("index","norm","soft","top"))):
        for prefix in globs:
            for i in range(3):
                include.add(RESULTS/folder/f"{prefix}-{i}.jsonl.gz")
    include.update(HERE/n for n in ("PUBLIC_CHAIN.md","PUBLISHED_MODELS.md","published_models.py","public_chain.py"))
    include.update(RESULTS/"tables"/(n+".csv") for n in
                   ("public_chain_ledger","public_chain_jobs","public_chain_policies","published_deployments","published_models"))
    for pattern in ("light*.py","greedy*.py","test_light*.py","test_greedy*.py","light_*.csv",
                    "light*protocol.sha256","greedy*protocol.sha256","provenance/greedy*/*",
                    "provenance/light*/*"):
        include.update(p for p in HERE.glob(pattern) if p.is_file())
    include.update(HERE/n for n in ("check_greedy.py","check_light_clock.py","LIGHT_CLOCKS.md","LIGHT.md","GREEDY.md","warper_documents.csv",
                                     "warper_assets.csv","warper_sources.csv"))
    for name in ("light","greedy"):
        include.update((RESULTS/"tables").glob(name+"_*.csv"))
    for name,n in (("light",6),("greedy",5),("light_clock",2)):
        for base,count in ((HERE/"attempts"/(name+"_preflight"),n),(RESULTS/name,3*n)):
            jobs=sorted(base.glob("*.jsonl.gz"))
            assert len(jobs)==count
            for p in jobs:
                include.add(p)
                for filename,h in data(p)[0]["digest"].items():
                    location=source(filename,h)
                    assert location,filename
                    include.add(location)
    for file in sorted(include):
        if file.name.endswith("protocol.sha256"):
            for line in file.read_text().splitlines():
                h,n=line.split()
                location=source(n,h)
                assert location,n
                include.add(location)
    yield from sorted(include)


def neighbors_readme():
    return """# How close is a regression to a developer's own benchmark?

Read the [A100 results](work/neighbors-study.pdf) and the
[table-linked edition](analysis/merge_neighbors_zh.md). The 17 changes
and 171 transcribed inputs were studied earlier. This sweep tests new
single-argument perturbations of those inputs. The first panel and
the eight Paddle changes are reported separately.
[One forward check](experiments/merge/TOPK_GUARD.md) was rejected on
a later draw. Its separate untimed control uses the same two binaries.

Open the [offline walk-through](work/merge-review.html) to compare
the recorded two-test orders and replay under six budgets. It links to
the same changes in 624 [model settings](experiments/merge/results/tables/consumer_settings.csv).
The original 552 [settings](experiments/merge/results/tables/published_deployments.csv)
concern eight PRs. The 72 supplementary settings concern the remaining
nine. See the [coverage figure](work/consumer-coverage.pdf).
Those deployment summaries are provided as context. The checks below
audit the local tests and the LightLLM follow-up. Regenerating the
linked models and the joint ledger requires the full archive.

A [dispatch experiment](experiments/merge/UNIT_DISPATCH.md) tests the
two changes with an observed reversal one integer step from an original
example. It includes two dry runs and six timed processes. The checks
compare the recorded GPU text digests and captured launch metadata.
See [the dispatch controls](work/dispatch-controls.pdf).
Rebuilding the intervention requires the measurement environment.
A [separate deployment check](experiments/merge/RMS_MODELS.md) follows
Paddle #77098 into two decoders, holding the native alignment results
apart from the layout and host interventions. This adds two dry runs
and six timed processes.

A further [LightLLM panel](experiments/merge/LIGHT.md) covers five changes
by one submitter plus one approximate component. It keeps separate
denominators. [Greedy selection](experiments/merge/GREEDY.md) follows
one of those five changes into complete forwards of five real models.
This extension adds 11 preflight logs and 33 timed logs. The
[matched clock follow-up](experiments/merge/LIGHT_CLOCKS.md) uses the
same 141 inputs for two changes. It adds two preflights and six timed
processes covering both default and prebound calls.

The [three-test study](experiments/merge/TRIPLETS.md) matches a power
of two with equidistant control centers and includes a uniform baseline.
It measures 2,835 cases in 22 dry runs and 66 timed processes. All
1,404 primary inputs are new to the designated comparison grids. Keep
the 1,431 inputs in partly previously tested sets separate. The standalone
checks take the earlier public gates and the prior inventory as given.

Extract this folder, enter it and run the following with Python 3.12.
No installation, GPU or network access is required.

```bash
sha256sum --quiet -c FILES.sha256
python3 -I -S experiments/merge/check_neighbors.py
python3 -I -S experiments/merge/check_author_orders.py
python3 -I -S experiments/merge/check_topk_guard.py
python3 -I -S experiments/merge/check_consumer_coverage.py
python3 -I -S experiments/merge/check_consumer_warnings.py
python3 -I -S experiments/merge/check_balanced.py
python3 -I -S experiments/merge/check_unit_dispatch.py
python3 -I -S experiments/merge/check_rms_model.py
python3 -I -S experiments/merge/check_triplets.py
python3 -I -S experiments/merge/check_light.py
python3 -I -S experiments/merge/check_light_clock.py
python3 -I -S experiments/merge/check_greedy.py
```

See [the audit notes](experiments/merge/CHECK_NEIGHBORS.md).
The smaller archive contains the independent audit script, the local
grid and scheduling code as references, public timing transcriptions,
17 dry runs, 51 full-grid measurements, 408 public-first jobs and the LightLLM results.
It adds the earlier logs that contain the 272 prior holdout tests for
[the matched test budgets](experiments/merge/BALANCED.md). The other modules
are provided for inspection. Use the full archive to rerun the primary
analysis with imports, common framework code and build manifests.
"""


def framework_stages():
    stages=FRAMEWORK_PARTS.copy()
    for module,n in (("bias_local",48),("bias_full",48),("warper",15),("vtrace",54),("tail_order",18),("topk_switch",3),("pd_rank",3),("soft_round",3),("soft_pad",3),("soft_scope",24),("shift",24),("shift_full",24)):
        if any((RESULTS/"tables").glob(module+"_*.csv")):
            stages[module]=n
    return stages


def framework_files():
    # The audit runner needs the study source tree including pinned shared helpers.
    yield from sources()
    for module,count in framework_stages().items():
        jobs=sorted((RESULTS/module).glob("*.jsonl.gz"))
        assert len(jobs)==count
        for path in jobs:
            rows=data(path)
            assert rows[-2]["kind"]=="complete"
            yield path
    for path in sorted((RESULTS/"tables").glob("*.csv")):
        if path.name.startswith(("framework_","fw_","properties_","geometry_","burst_","bias_","warper_","vtrace_","tail_order_","topk_switch_","pd_rank_","soft_round_","soft_pad_","soft_scope_","shift_")):
            yield path
    for name in ("framework","fw_geometry","fw_properties","fw_dispatch","bias","pd_rank","fw_rounddiv","fw_roundmul","fw_paddiv","fw_padmul","fw_padguard","fw_scopeinv","fw_scopeboth"):
        yield RESULTS/(name+"_builds.csv")
    yield RESULTS/"fw_round_code.csv"
    yield RESULTS/"fw_round_listing.csv"
    for name in ("work/framework-study.pdf","analysis/merge_framework_zh.md"):
        yield ROOT/name
    for path in sorted((ROOT/"analysis/merge").rglob("*")):
        if path.is_file() and "__pycache__" not in path.parts and path.suffix in (".css",".py",".txt",".svg"):
            yield path


def framework_readme():
    stages=framework_stages()
    flags={"bias_local":"local","bias_full":"full","warper":"lm","vtrace":"vision","tail_order":"tails","topk_switch":"choices","pd_rank":"ranks","soft_round":"numerators",
           "soft_pad":"padding","soft_scope":"remedies","shift":"penalties","shift_full":"shift_full"}
    parts=[v for name,v in flags.items() if name in stages]
    consumers=("" if not parts else "python3 -I -S experiments/merge/check_consumers.py --only "+" ".join(parts)+"\n")
    return f"""# Testing 40 OneFlow and Paddle optimizations

[Read the illustrated report](work/framework-study.pdf) or use the
[linked data edition](analysis/merge_framework_zh.md).
[Design and limitations](experiments/merge/FRAMEWORK_EXEC.md) and
[independent checks](experiments/merge/CHECK_FRAMEWORK.md).

This extension is separate from the earlier 174 changes. It includes {sum(stages.values())}
completed A100 measurement logs. The shared project sources and a small set
of legacy study inputs support a clean offline rebuild. Other experiments
and the model checkpoints are outside this archive.

## Verify

Run inside the extracted framework-evidence folder. The standalone checks
require coreutils and Python 3.12 only. For the final line, install
experiments/merge/audit-requirements.txt into an isolated environment.

```bash
sha256sum --quiet -c FILES.sha256
python3 -I -S experiments/merge/check_framework.py
{consumers}python -m experiments.merge.verify --jobs 4 --stage {' '.join(stages)} lineage
```

The [source audit](experiments/merge/FW_LINEAGE.md) distinguishes recorded
PR tips from landed revisions. The offline analysis uses frozen Git and
compiler digests and never rebuilds historical binaries.
The framework reader independently recomputes main decisions in 60 logs.
The consumer reader follows the additional {sum(stages.get(k,0) for k in flags)} logs through the primary classifications.
The last command reconstructs all listed stages without CUDA or a network.
"""


def limits_files():
    yield from sources()
    for name,n in (("bounds",12),("residency",12),("proposals",18)):
        paths=sorted((RESULTS/name).glob("*.jsonl.gz"))
        assert len(paths)==n
        for path in paths:
            assert data(path)[-2]["kind"]=="complete"
            yield path
        yield from sorted((RESULTS/"tables").glob(name+"_*.csv"))
    for name in ("bounds_machine.csv","bounds_builds.csv"):
        yield RESULTS/name
    for name in ("work/topk-case.pdf","analysis/merge_topk_zh.md","work/topk-limits.pdf","work/topk-resource.pdf"):
        yield ROOT/name
    for path in sorted((ROOT/"analysis/merge").rglob("*")):
        if path.is_file() and "__pycache__" not in path.parts and path.suffix in (".css",".py",".txt",".svg"):
            yield path


def limits_readme():
    return """# PyTorch TopK, before and after a documented performance regression

Read the [case study](work/topk-case.pdf) or [linked text](analysis/merge_topk_zh.md).
[Launch controls](work/topk-limits.pdf) and [resource controls](work/topk-resource.pdf).
The [operator protocol](experiments/merge/BOUNDS.md),
 [resource intervention](experiments/merge/RESIDENCY.md) and
[detector protocol](experiments/merge/PROPOSALS.md) explain the samples.
This is one retrospective case, separate from the 174 and 40 change panels.
The two edits are different adjacent pairs. Time ratios always put the
512 limit in the numerator. Only the initial forward edit is applied
in the detector study.

## Verify

Run inside the extracted topk-evidence folder. The independent reader
uses Python 3.12, the input grids, compiler manifest and all 42 logs from
the operator, resource and detector studies. It consults the released
result tables only to check agreement.
To rebuild the CSV analysis as well, install the pinned packages from
experiments/merge/audit-requirements.txt into a separate environment.

```bash
sha256sum --quiet -c FILES.sha256
python3 -I -S experiments/merge/check_limits.py
python -m experiments.merge.verify --jobs 2 --stage bounds residency proposals
```

No model weights, upstream repository checkouts, GPUs or network access
are needed for these offline checks.
"""


def timing_files():
    """The complete raw files named in the workload index plus standalone readers."""
    with (RESULTS/"tables/workload_index.csv").open(encoding="utf-8") as f:
        items=list(csv.DictReader(f))
    logs={t["log"+j] for t in items for j in "012" if t["log"+j]}
    assert len(items)==2367 and len(logs)==451
    for name in sorted(logs):
        file=RESULTS/name
        assert file.resolve().is_relative_to(RESULTS.resolve()) and name.endswith(".jsonl.gz")
        assert data(file)[-1]["kind"]=="done"
        yield file
    for name in ("workload_index","change_index","retention_changes"):
        yield RESULTS/"tables"/(name+".csv")
    for name in ("recheck.py","RECHECK.md","check_retention.py","PRIMARY.md"):
        yield HERE/name


def timing_readme():
    return """# When GPU Kernel Optimizations Regress

A100 · Primary timing audit · Python 3.12 · No external packages

~~~bash
sha256sum --quiet -c FILES.sha256
python3 -I -S experiments/merge/recheck.py
python3 -I -S experiments/merge/check_retention.py
~~~

Read the [scope, table keys and limitations](experiments/merge/PRIMARY.md).
The full study archive contains the original numerical checks, ancillary
experiments and complete analysis pipeline. This subset verifies timing
decisions conditional on the supplied eligibility and workload ledger.
"""


def evidence_files():
    """A reader for each research question, plus the offline explorers."""
    yield from timing_files()
    for name in ("check_width.py","check_grid.py","check_trajectory.py","gn_prefix_inputs.csv","SMALL.md"):
        yield HERE/name
    for name in ("width_summary","width_bounds","later_grid_replication","later_grid_summary","gn_prefix_estimates"):
        yield RESULTS/"tables"/(name+".csv")
    for arm,n in (("later_grid",30),("gn_prefix",9)):
        logs=sorted((RESULTS/arm).glob("*.jsonl.gz"))
        assert len(logs)==n
        for p in logs:
            assert data(p)[-1]["kind"]=="done"
            yield p
    for folder,n in (("rollback",3),("zoo_replay",15)):
        logs=sorted((RESULTS/folder).glob("*.jsonl.gz"))
        assert len(logs)==n
        for p in logs:
            assert data(p)[-1]["kind"]=="done"
            yield p
    for name in ("ort_cells","rollback_cases","zoo_transport"):
        yield RESULTS/"tables"/(name+".csv")
    for name in ("check_tile.py","CHECK_TILE.md"):
        yield HERE/name
    for name in ("check_augment.py","CHECK_AUGMENT.md","AUGMENT.md","AUGMENT_SUM.md","ADD_ONE.md","review_pairs.csv","fw_public_numbers.csv","framework_grid.csv"):
        yield HERE/name
    for name in ("review_panels","fw_published_panels","augment_panels","augment_sum_panels","augment_sum_tests",
                 "add_one_panels","add_one_steps","add_one_examples"):
        yield RESULTS/"tables"/(name+".csv")
    logs=sorted((RESULTS/"framework").glob("*.jsonl.gz"))
    assert len(logs)==15
    for p in logs:
        assert data(p)[-1]["kind"]=="done"
        yield p
    for prefix in ("group/group","kv_history/mixed","kv_history/q25_3","lm_scope/29512-q25_3"):
        for i in range(3):
            p=RESULTS/f"{prefix}-{i}.jsonl.gz"
            assert data(p)[-1]["kind"]=="done"
            yield p
    for name in ("group_factorial","kv_mixed_summary","transfer_settings"):
        yield RESULTS/"tables"/(name+".csv")
    for name in ("check_core.py","CHECK_CORE.md"):
        yield HERE/name
    for name in ("tile-study.pdf","merge-augmentation.pdf","merge-panel.html","merge-explorer.html","model-impact.html","merge-findings.pdf"):
        yield ROOT/"work"/name


def evidence_readme():
    return """# When GPU Kernel Optimizations Regress

An Empirical Study of Workload Sensitivity and Model-Level Impact

- [Read the first five checks and their limits](experiments/merge/SMALL.md).
- [Check the Tile figure](experiments/merge/CHECK_TILE.md) against
  [all three panels](work/tile-study.pdf) with the sixth reader.
- Use the [seventh reader](experiments/merge/CHECK_AUGMENT.md) to check the [augmentation figure](work/merge-augmentation.pdf)
  and both aggregate decisions on all supplemental subsets.
- [Read the four-page research note](work/merge-findings.pdf) and
  [check the GroupNorm, paged attention and SwiGLU examples](experiments/merge/CHECK_CORE.md)
  with the eighth reader.
- [Explore the 17 original benchmark panels](work/merge-panel.html) and change the selected input set.
- Download or extract the HTML files into the same directory, then
  open [the changes](work/merge-explorer.html) and [model settings](work/model-impact.html).
- From the extracted archive root, use Python 3.12 on Linux. These
  commands work offline without extra packages, weights or CUDA.

~~~bash
sha256sum --quiet -c FILES.sha256
python3 -I -S experiments/merge/recheck.py
python3 -I -S experiments/merge/check_retention.py
python3 -I -S experiments/merge/check_width.py
python3 -I -S experiments/merge/check_grid.py
python3 -I -S experiments/merge/check_trajectory.py
python3 -I -S experiments/merge/check_tile.py
python3 -I -S experiments/merge/check_augment.py
python3 -I -S experiments/merge/check_core.py
~~~

This archive contains 535 compressed raw logs for selected results.
The full audit archive includes the remaining logs, all configuration
and analysis code, and the other checks described in the report.
"""


def nms_files():
    """All raw inputs of the NMS reader, including the zero-switch detector."""
    for group,n in (("models",21),("heap",12),("cap",3),("offset",8)):
        logs=sorted((RESULTS/("nms_"+group)).glob("*.jsonl.gz"))
        assert len(logs)==n
        for p in logs:
            assert data(p)[-1]["kind"]=="done"
            yield p
    for name in ("nms_heap_effects","nms_model_requests","nms_model_effects","nms_offset_counts"):
        yield RESULTS/"tables"/(name+".csv")
    for name in ("check_nms.py","CHECK_NMS.md"):
        yield HERE/name
    for name in ("nms-boundary.pdf","nms-study.pdf"):
        yield ROOT/"work"/name


def nms_readme():
    return """# When GPU Kernel Optimizations Regress

A100 · Torchvision NMS case studies · 44 complete raw logs

[Host boundary](work/nms-boundary.pdf) · [Model impact](work/nms-study.pdf) ·
[Reader guide and limitations](experiments/merge/CHECK_NMS.md)

From this directory use Python 3.12 without additional packages.

~~~bash
sha256sum --quiet -c FILES.sha256
python3 -I -S experiments/merge/check_nms.py
~~~
"""


def board_files():
    from .check_device_keys import LEDGER,template
    paths=[HERE/"check_device_keys.py",HERE/"test_device_keys.py",*HERE.glob("DEVICE*.md")]
    for key,n in LEDGER.items():
        path=RESULTS/"tables"/("device_"+key+".csv")
        template(path,n)
        paths.append(path)
    return sorted(paths)


def board_readme():
    return """# A100 reference and blank GH200 and RTX 6000 Ada tables

[How to use the 17 files](experiments/merge/DEVICE_EXTRA.md).
[Reference templates](experiments/merge/results/tables/).

The tables contain 34,770 keys across experiments, phases and controls.
A key is local to a table. These are not independent PRs. No later
board has been measured. This package is for matching inputs and does
not contain a port of the CUDA bindings. The main archive contains
the source mappings and build and measurement protocols.

~~~bash
sha256sum --quiet -c FILES.sha256
python3 -I -S experiments/merge/check_device_keys.py
~~~
"""


def sparse_files():
    """Complete row-layout study, with raw inversions and both standalone readers."""
    group={HERE/k for k in ("BAGS.md","SEGMENTS.md","SPARSE_TRANSFER.md","check_bags.py","check_segments.py",
                              "test_bags.py","test_segments.py","sparse_transfer.py")}
    for stem,n in (("bags",2),("segments",1)):
        group.update(HERE.glob(stem+"*.py"))
        group.update(HERE.glob(stem+"*.csv"))
        group.update(RESULTS.glob(stem+"_*.csv"))
        for md in HERE.glob(stem+"*protocol.sha256"):
            group.add(md)
            for line in md.read_text().splitlines():
                h,name=line.split(maxsplit=1)
                path=recorded_source(name,h)
                assert path,(name,h)
                group.add(path)
        for folder,count in ((HERE/"attempts"/(stem+"_preflight"),n),(RESULTS/stem,n*3)):
            logs=sorted(folder.glob("*.jsonl.gz"))
            assert len(logs)==count
            for f in logs:
                raw=data(f)
                assert raw[-2]["kind"]=="complete"
                for k,v in raw[0]["digest"].items():
                    path=recorded_source(k,v)
                    assert path
                    group.add(path)
                group.add(f)
        group.update((RESULTS/"tables").glob(stem+"_*.csv"))
    group.update((RESULTS/"tables").glob("sparse_transfer_*.csv"))
    for key in ("bags","segments"):
        group.add(RESULTS/"tables"/("device_"+key+".csv"))
    for name in ("analysis/merge_sparse_zh.md","analysis/merge/figures/segment-layout.svg",
                 "analysis/merge/listdoc.py","analysis/merge/list_figure.py",
                 "work/sparse-study.pdf","work/segment-layout.pdf"):
        group.add(ROOT/name)
    return sorted(group)


def sparse_readme():
    return """# When GPU Kernel Optimizations Regress

## FBGEMM forward checks and integer reductions on one A100

[Read the case study](work/sparse-study.pdf) or the [table-linked edition](analysis/merge_sparse_zh.md).
[English vector figure](work/segment-layout.pdf)

The two opt-in bounds checks share one family. The integer sum has
a different implementation in the same project. They do not enter
the prevalence screen. Read [the limits](experiments/merge/BAGS.md)
and [the reduction design](experiments/merge/SEGMENTS.md) before
extrapolating to other applications.

All twelve preflight and timed process logs are included. Use Python
3.12 inside this directory to validate the two studies from raw logs
and check the integrity of all linked tables.

~~~bash
sha256sum --quiet -c FILES.sha256
python3 -I -S experiments/merge/check_bags.py
python3 -I -S experiments/merge/check_segments.py
~~~

This subset supports standalone verification. The complete audit
archive contains build dependencies, auxiliary scripts and the offline
recomputation of the cross-study joins. The standalone readers require
no published CUDA code, graph datasets, model weights, GPU or network.
"""


def files(partial,portable=PORTABLE):
    yield from sources()
    for p in sorted((HERE/"attempts").rglob("*")):
        if p.is_file():
            yield p
    for p in sorted(RESULTS.rglob("*")):
        if not p.is_file():
            continue
        relative=p.relative_to(RESULTS)
        if partial:
            if len(relative.parts)>1 and relative.parts[0] not in SUBSET and (relative.parts[0]!="tables" or len(relative.parts)!=2):
                continue
        assert p.name.endswith((".jsonl.gz",".txt",".csv",".jsonl")),relative
        if p.name.endswith(".jsonl.gz"):
            assert data(p)[-1]["kind"]=="done",p
        yield p
    if partial:
        return
    # Catch accidentally unarchived or accidentally included measurement files.
    inventory=RESULTS/"tables/inventory.csv"
    with inventory.open() as f:
        indexed={RESULTS/x["arm"]/(x["job"]+".jsonl.gz"):x["file_sha"] for x in csv.DictReader(f)}
    assert indexed=={p:sha256(p.read_bytes()).hexdigest() for p in RESULTS.rglob("*.jsonl.gz")}
    for p in sorted((ROOT/"analysis/merge").rglob("*")):
        if p.is_file() and "__pycache__" not in p.parts:
            assert p.suffix in (".css",".html",".js",".py",".md",".txt",".svg"),p
            yield p
    for name in portable:
        yield ROOT/name


def introduction(partial):
    title="When GPU Kernel Optimizations Regress"
    report=("" if partial else """
- [Chinese research synthesis](work/merge-digest.pdf) with [links to each table](analysis/merge_digest_zh.md)
- Browse [the findings](analysis/merge/README.md) and [case links](analysis/merge/CASES.md).
- [Absolute latency and relative speedup under two attention layouts](work/coat-layout.pdf) and [layout comparison](experiments/merge/COAT_LAYOUT.md)
- [All seventeen paired changes in model settings](work/consumer-coverage.pdf) and [model coverage](experiments/merge/CONSUMER_COVERAGE.md)
- [Distribution and dispatch in FBGEMM](work/sparse-study.pdf) with [measured offsets](experiments/merge/results/tables/sparse_transfer_inputs.csv) and [paired layout figure](work/segment-layout.pdf)
- [All eight published-panel regressions in model settings](work/published-models.pdf) and [per-change ledger](experiments/merge/results/tables/published_models.csv)
- [Same wall clock across execution modes](work/nf4-execution.pdf) and [pre-merge runs linked to deployments](experiments/merge/results/tables/public_chain_ledger.csv)
- [Same-input dispatch controls](work/dispatch-controls.pdf) for the two one-step reversals
- [Interactive two-test review](work/merge-review.html) with all 408 pre-merge schedules and measured model outcomes
- [Single-argument changes to author examples](work/neighbors-study.pdf) with [table links](analysis/merge_neighbors_zh.md), [LightLLM](experiments/merge/LIGHT.md) and [greedy selection in five models](experiments/merge/GREEDY.md)
- [GroupNorm and RMSNorm interventions](work/groupnorm-controls.pdf) and [equal-count placement](work/groupnorm-sites.pdf)
- [Two-framework extension](work/framework-study.pdf) and [links to the underlying tables](analysis/merge_framework_zh.md)
- [PyTorch TopK case](work/topk-case.pdf), [figure](work/topk-limits.pdf) [resource controls](work/topk-resource.pdf) and [supporting tables](analysis/merge_topk_zh.md)
- [Four-page English research note](work/merge-findings.pdf) with [direct links to the data](analysis/merge_findings_en.md)
- [Published-panel augmentation figure](work/merge-augmentation.pdf), [vector source](analysis/merge/figures/merge-augmentation.svg) and [interactive test selection](work/merge-panel.html)
- [ONNX Runtime Tile case figure](work/tile-study.pdf) and [the matching SVG](analysis/merge/figures/tile-change.svg)
- [GatherElements control figure](work/gather-controls.pdf) and [the matching SVG](analysis/merge/figures/gather-controls.svg)
- [NMS workload figure](work/nms-study.pdf) and [the matching SVG](analysis/merge/figures/nms-change.svg)
- [NMS host allocation figure](work/nms-boundary.pdf) and [the matching SVG](analysis/merge/figures/nms-boundary.svg)
- Read the [short briefing](work/merge-brief.pdf) or its [Markdown edition](analysis/merge_brief_zh.md).
- Explore the [detailed report with complete case studies](work/merge-study.pdf).
- [Markdown with direct table links](analysis/merge_study_zh.md)
- [Local interactive explorer](work/merge-explorer.html)
- [Model effects by position and path](work/model-impact.html)
- [Protocols, data dictionary and limitations](experiments/merge/README.md)
""")
    command="python -m experiments.merge.verify"+(" --stage core bridge rebuild" if partial else "")
    check="" if partial else ("python3 -I -S experiments/merge/recheck.py\n"
                              "python3 -I -S experiments/merge/check_retention.py\n"
                              "python3 -I -S experiments/merge/check_width.py\n"
                              "python3 -I -S experiments/merge/check_augment.py\n"
                              "python3 -I -S experiments/merge/check_grid.py\n"
                              "python3 -I -S experiments/merge/check_trajectory.py\n"
                              "python3 -I -S experiments/merge/check_tile.py\n"
                              "python3 -I -S experiments/merge/check_core.py\n"
                              "python3 -I -S experiments/merge/check_nms.py\n"
                              "python3 -I -S experiments/merge/check_framework.py\n"
                              "python3 -I -S experiments/merge/check_consumers.py\n"
                              "python3 -I -S experiments/merge/check_limits.py\n"
                              "python3 -I -S experiments/merge/check_neighbors.py\n"
                              "python3 -I -S experiments/merge/check_author_orders.py\n"
                              "python3 -I -S experiments/merge/check_balanced.py\n"
                              "python3 -I -S experiments/merge/check_unit_dispatch.py\n"
                              "python3 -I -S experiments/merge/check_rms_model.py\n"
                              "python3 -I -S experiments/merge/check_unflagged.py\n"
                              "python3 -I -S experiments/merge/check_consumer_coverage.py\n"
                              "python3 -I -S experiments/merge/check_consumer_warnings.py\n"
                              "python3 -I -S experiments/merge/check_device_keys.py\n"
                              "python3 -I -S experiments/merge/check_topk_guard.py\n"
                              "python3 -I -S experiments/merge/check_bags.py\n"
                              "python3 -I -S experiments/merge/check_segments.py\n"
                              "python3 -I -S experiments/merge/check_triplets.py\n"
                              "python3 -I -S experiments/merge/check_published.py\n"
                              "python3 -I -S experiments/merge/check_published_points.py\n"
                              "python3 -I -S experiments/merge/check_consumer_uniform.py\n"
                              "python3 -I -S experiments/merge/check_coat_layout.py\n"
                              "python3 -I -S experiments/merge/check_light.py\n"
                              "python3 -I -S experiments/merge/check_light_clock.py\n"
                              "python3 -I -S experiments/merge/check_greedy.py\n"
                              "python3 -I -S experiments/merge/check_clock.py\n")
    return f"""# {title}

A100 · Workload sensitivity and model-level impact
{report}
## Offline check

Use Python 3.12 on Linux with the two packages pinned in
[the small offline environment](experiments/merge/audit-requirements.txt).
From this folder, with those packages available, run

```bash
sha256sum --quiet -c FILES.sha256
{check}{command}
python -m unittest discover -t . -s experiments/merge -p 'test_*.py'
```

The manifest checks the shipped bytes. In the full archive the
standard-library readers start with the primary timing result and check
the threshold and aggregate decisions, sampled subsets, extensions to
published panels, crossed controls and ordered GroupNorm replacements.
They trace the Tile, Attention, SwiGLU and NMS results to measurements.
Further checks cover the OneFlow and Paddle study, its downstream
consumers and the PyTorch TopK case. The checks for the 17 published
admissions cover single-argument changes, testing costs, public-first
measurements, matched count budgets and the host dispatch experiments.
The deployment check follows
all eight original regressions into their consumer studies, including
the CoaT logs. Other readers check the LightLLM panel, greedy selection
in five models and the NF4 timer comparisons.
The verifier recomputes the analysis tables in a
temporary directory. The last command runs the tests. No CUDA, network, model weights, external repositories or
Git checkout are needed to audit the tables. The checksum manifest is
a corruption check for this release. The files retained in
experiments/merge/attempts document interruptions and untimed checks.
No timing values from this directory enter effect estimates. The
control_history checks reconstruct the numerical diagnostic and verify
that the original failed control is still excluded.
"""


def member(name,folder="merge-study"):
    info=ZipInfo(folder+"/"+name,date_time=(2026,12,25,0,0,0))
    info.compress_type=ZIP_DEFLATED
    info.create_system=3
    info.external_attr=0o100644<<16
    return info


def a100_snapshot():
    """Freeze the measured portion of the plan without inventing files for held studies."""
    from .verify import snapshot_stages
    stages=snapshot_stages()
    assert len(stages)==168
    assert {"integrity","forward_clock","public_chain","bags","segments","sparse_transfer",
            "mapping","mapping_rebuild","rq_evidence"}.issubset(stages)
    assert not set(stages).intersection({"routed","consumer_coverage","mlp_queue"})
    with (HERE/"a100_close.csv").open() as f:
        todo=list(csv.DictReader(f))
    with (HERE/"a100_pause.csv").open() as f:
        previous=list(csv.DictReader(f))
    assert [r for r in previous if r["group"] not in ("bags","segments")]==[
        r for r in todo if r["state"]!="completed"]
    assert sum(r["state"]=="paused" for r in todo)==57
    assert len({r["group"] for r in todo if r["state"]=="paused"})==13
    assert sorted((r["group"],r["args"]) for r in todo if r["state"]=="completed")==[
        (group,arg) for group in ("bags","mapping","segments") for arg in ("","--smoke")]
    for r in todo:
        if r["state"]=="paused" and r["target"]:
            assert not (HERE/r["target"]).exists()
        if r["state"]=="completed":
            base=(HERE/"attempts"/(r["group"]+"_preflight") if r["args"] else RESULTS/r["group"])
            assert sorted(base.glob("*.jsonl.gz"))==[HERE/p for p in r["recorded_files"].split()]
        for name,h in zip(r["recorded_files"].split(),r["sha256"].split(),strict=True):
            assert sha256((HERE/name).read_bytes()).hexdigest()==h
    for name,n in {"forward_clock":18,"author_orders":408,"bags":6,"segments":3,"mapping":12}.items():
        assert len(list((RESULTS/name).glob("*.jsonl.gz")))==n
    held={"work/consumer-coverage.pdf","work/dispatch-controls.pdf"}
    assert held<=set(PORTABLE)
    docs=[p for p in PORTABLE if p not in held]+["analysis/merge_checkpoint_zh.md"]
    return sorted(files(False,portable=docs)),"merge-a100", """# A100 study closeout, 27 December 2026

**When GPU Kernel Optimizations Regress**
*An Empirical Study of Workload Sensitivity and Model-Level Impact*

Start with the [15-page report](work/a100-findings.pdf), [table links](analysis/merge_rq_zh.md)
and [offline explorer of 125 admitted PRs](work/rq-workloads.html).
The [reproduction guide](experiments/merge/RQ_EVIDENCE.md) distinguishes
the 174 landed changes, the optional FBGEMM diagnostics, and the model
studies. Raw measurements, code, plans, input definitions, source pins,
build digests and interpretation limits are included. The [remaining
queue](experiments/merge/a100_close.csv) is paused. No model weights,
network or GPU access is necessary for the archived analysis.

From this directory, with Python 3.12 and the versions pinned in
experiments/merge/audit-requirements.txt, run the following offline checks.

~~~bash
sha256sum --quiet -c FILES.sha256
python -m experiments.merge.verify --a100 --jobs 4
python -m experiments.merge.partitions --partial
python -m unittest discover -t . -s experiments/merge -p 'test_*.py'
~~~

These focused checks require only the standard library.

~~~bash
python3 -I -S experiments/merge/recheck.py
python3 -I -S experiments/merge/check_neighbors.py
python3 -I -S experiments/merge/check_author_orders.py
python3 -I -S experiments/merge/check_published.py
python3 -I -S experiments/merge/check_published_points.py
python3 -I -S experiments/merge/check_clock.py
python3 -I -S experiments/merge/check_rq.py
python3 -I -S experiments/merge/check_bags.py
python3 -I -S experiments/merge/check_segments.py
python3 -I -S experiments/merge/check_mapping.py
~~~

The snapshot was built with python -m experiments.merge.bundle --a100-snapshot.
The manifest covers sources, protocols, measured inputs, attempts, tables
and reports. Hardware rows for future devices remain unmeasured.
"""


def bundle(path,partial=False,timing=False,evidence=False,nms=False,framework=False,limits=False,neighbors=False,sparse=False,boards=False,snapshot=False):
    assert list(protocols())
    assert sum((partial,timing,evidence,nms,framework,limits,neighbors,sparse,boards,snapshot))<=1
    for output,active in ((DEFAULT,not (partial or timing or evidence or nms or framework or limits or neighbors or sparse or boards or snapshot)),(A100_SNAPSHOT,snapshot),(BOARDS,boards),(SPARSE,sparse),(TIMINGS,timing),(EVIDENCE,evidence),(NMS,nms),(FRAMEWORK,framework),(LIMITS,limits),(NEIGHBORS,neighbors)):
        assert active or path.resolve()!=output.resolve()
    if path.exists() and not path.is_file():
        raise ValueError(path)
    if snapshot:
        src,folder,info=a100_snapshot()
    elif boards:
        src,folder,info=board_files(),"device-templates",board_readme()
    elif sparse:
        src,folder,info=sparse_files(),"sparse-evidence",sparse_readme()
    elif neighbors:
        src,folder,info=sorted(neighbors_files()),"neighbors-evidence",neighbors_readme()
    elif limits:
        src,folder,info=sorted(limits_files()),"topk-evidence",limits_readme()
    elif framework:
        src,folder,info=sorted(framework_files()),"framework-evidence",framework_readme()
    elif nms:
        src,folder,info=sorted(nms_files()),"nms-evidence",nms_readme()
    elif evidence:
        src,folder,info=sorted(evidence_files()),"merge-evidence",evidence_readme()
    elif timing:
        src,folder,info=sorted(timing_files()),"merge-timing",timing_readme()
    else:
        src,folder,info=sorted(files(partial)),"merge-study",introduction(partial)
    assert len(src)==len(set(src))
    assert not any(p.is_symlink() for p in src)
    assert all(p.is_file() and p.resolve().is_relative_to(ROOT) for p in src)
    assert path.resolve() not in src and not path.resolve().is_relative_to(HERE)
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+".writing")
    hashes={}
    def add(name,buf):
        assert name not in hashes and "\n" not in name
        z.writestr(member(name,folder),buf)
        hashes[name]=sha256(buf).hexdigest()

    with ZipFile(tmp,"w",allowZip64=True) as z:
        add("README.md",info.encode())
        for p in src:
            add(p.relative_to(ROOT).as_posix(),p.read_bytes())
        content="".join(f"{h}  {k}\n" for k,h in sorted(hashes.items()))
        add("FILES.sha256",content.encode())
    with ZipFile(tmp) as z:
        assert len(z.namelist())==len(hashes)
        for name,h in hashes.items():
            assert sha256(z.read(folder+"/"+name)).hexdigest()==h
    tmp.replace(path)
    print("Archive",path,"files",len(hashes),"bytes",path.stat().st_size,sha256(path.read_bytes()).hexdigest())


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dest",type=Path)
    subset=p.add_mutually_exclusive_group()
    subset.add_argument("--core",action="store_true",help="Small development-only copy")
    subset.add_argument("--timing",action="store_true",help="Only the raw primary timing audit")
    subset.add_argument("--evidence",action="store_true",help="Six standalone readers spanning the three RQs")
    subset.add_argument("--nms",action="store_true",help="NMS controls and paired detector figures")
    subset.add_argument("--framework",action="store_true",help="OneFlow and Paddle study with independent checks")
    subset.add_argument("--neighbors",action="store_true",help="Perturbations of 171 matched examples")
    subset.add_argument("--limits",action="store_true",help="TopK operator and detector case study")
    subset.add_argument("--boards",action="store_true",help="A100 templates for later devices")
    subset.add_argument("--a100-snapshot",action="store_true",help="Only the measured and verified A100 checkpoint")
    subset.add_argument("--sparse",action="store_true",help="FBGEMM row layouts and segmented reduction")
    args=p.parse_args()
    target=A100_SNAPSHOT if args.a100_snapshot else BOARDS if args.boards else SPARSE if args.sparse else NEIGHBORS if args.neighbors else LIMITS if args.limits else FRAMEWORK if args.framework else NMS if args.nms else EVIDENCE if args.evidence else TIMINGS if args.timing else DEFAULT
    bundle(args.dest or target,args.core,args.timing,args.evidence,args.nms,args.framework,args.limits,args.neighbors,args.sparse,args.boards,args.a100_snapshot)
