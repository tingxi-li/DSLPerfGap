"""Audit archived runs and regenerate descriptive tables without weights or a GPU."""
import argparse
import csv
import hashlib
import json
import math
import tempfile
from collections import Counter
from itertools import pairwise
from pathlib import Path

from . import (
    alarm,
    budget_report,
    evidence,
    extension_report,
    external_report,
    fixed_report,
    group_report,
    kv_report,
    literals,
    mechanisms,
    model_report,
    paged_report,
    probe_report,
    report,
    shape_report,
    startup_report,
)
from .assets import MODELS, REV, digest
from .report import HERE, RESULTS, read
from .schedule import CACHES, POLICIES, filename
from .shape_assets import batches
from .vision_assets import CORPUS_HASH, MODEL_HASH, indices


def csv_rows(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def check_source(path, log):
    assert "A100" in log["gpu"], path
    assert log["packages"]["torch"] == "2.8.0+cu126"
    assert log["packages"]["triton"] == "3.4.0"
    new = path.name.startswith("runtime_new")
    assert log["packages"]["tilelang"] == ("0.1.11" if new else "0.1.6.post1")
    for name, sha in log["digest"].items():
        p = HERE / name
        if not p.exists() and name == "tilelang_impl.py":
            p = HERE.parents[1] / "ViperBench/embedding" / name
        if not p.exists() and name == "logsumexp_opt.py":
            p = HERE.parent / "opt_kernels" / name
        if digest(p) == sha:
            continue
        # See CHANGELOG.md. prep=None times execute the same branch.
        assert name == "common.py" and path.name.startswith("reductions"), (path, name)
        old = p.read_text().replace("10000000 if prep else 600000", "600000")
        assert hashlib.sha256(old.encode()).hexdigest() == sha, (path, name)


def check_embedding(folder):
    data = json.loads((folder / "embedding.json").read_text())
    assert data == json.loads((folder / "embedding_new.json").read_text())
    assert [r["tokens"] for r in data] == [2048, 131070, 131071, 131072]
    assert [r["row_tiles"] for r in data] == [1024, 65535, 65536, 65536]
    assert all(r["exact"] for r in data)
    legacy = json.loads((folder / "embedding_tilelang.json").read_text())
    assert legacy["overall"] == "PASS" and len(legacy["test_cases"]) == 4
    assert all(r["status"] == "PASS" and r["max_err"] == 0 for r in legacy["test_cases"])


def check_runtime(data, times):
    signatures = [r for r in data if r["kind"] == "kernel"]
    assert len(signatures) == 18
    for r in signatures:
        src = HERE.parent / "cliff" / r["variant"] / f'{r["op"]}_tilelang.py'
        assert digest(src) == r["sha"], src
    equals = [r for r in data if r["kind"] == "equivalence"]
    assert len(equals) == 2
    assert {r["op"] for r in equals} == {"softmax", "log_softmax"}
    assert len({r["op"] for r in times}) == 10
    assert len({(r["phase"], r["op"]) for r in times}) == 20
    assert all(len(r["order"]) == 21 for r in times)
    checks = {(r["op"], r["arm"]) for r in data if r["kind"] == "check"}
    for phase in ("direct", "graph"):
        assert checks == {(r["op"], k) for r in times if r["phase"] == phase for k in r["samples"]}


def check_rows(folder):
    check_embedding(folder)
    count = observations = 0
    folds = {}
    precision = {}
    extra = {}
    images = set()
    new_images = set()
    setup_images = set()
    lookup = set()
    records = {}
    for path in sorted(folder.rglob("*.jsonl.gz")):
        data = read(path)
        check_source(path, data[0])
        assert all(r["hw"]["other"] == 0 for r in data if "hw" in r), path
        assert all(a["s"] <= b["s"] for a, b in pairwise(data)), path
        times = [x for x in data if x["kind"] == "time"]
        records[path.name] = len(times)
        count += 1
        observations += sum(len(t["order"])*len(t["samples"]) for t in times)
        if data[1]["kind"] == "model":
            assert not data[1]["smoke"] and data[1]["external"] == REV
            docs = data[1]["docs"]
            run = int(path.name.split(".")[0][-1])
            full = [r for r in times if r["phase"] == "full"]
            if path.name.startswith("training"):
                assert len(set(docs)) == 16 and len(full) == 3 * 16
                assert len(times) == 3 * 16 * 9
                extra[run] = set(docs)
            else:
                assert 24 == len(set(docs)) and set(docs) == folds.setdefault(run, set(docs))
                assert docs[8:] == [r["request"] for r in full[:16]]
                assert len(full) == 2 * len(MODELS[data[1]["model"]][2]) * 16
                assert all(len(r["order"]) == 9 and len(r["samples"]) == 6 for r in full)
                for r in data:
                    if r["kind"] == "check" and r["arm"] in ("inc", "aa"):
                        assert r["exact"]
        if path.name.startswith("rounding"):
            checkpoints = [r for r in data if r["kind"] == "checkpoint"]
            assert len(checkpoints) == 2 and checkpoints[0]["docs"] == checkpoints[1]["docs"]
            assert len(set(checkpoints[0]["docs"])) == 7 and len(times) == 5*3*7
            precision[path.name] = set(checkpoints[0]["docs"])
        if path.name.startswith("scoring"):
            assert data[1]["kind"] == "scorer" and not data[1]["smoke"]
            assert len(times) == 2 * (1+2*12) and len(set(data[1]["docs"])) == 12
            precision[path.name] = set(data[1]["docs"])
            for row in data:
                if row["kind"] == "compiler":
                    assert row["sha"] == digest(folder / f'scoring_{row["stack"]}.csv')
                if row["kind"] == "decision":
                    assert row["s"] < min(t["s"] for t in times if
                                         t["tokens"] == row["tokens"] and t["phase"] != "dev")
            assert len([r for r in data if r["kind"] == "boundary"]) == 24
            assert len([r for r in data if r["kind"] == "check"]) == len(times)*8
        if path.name.startswith("gradient"):
            assert data[1]["kind"] == "diagnostic" and data[1]["external"] == REV
            precision[path.name] = set(data[1]["docs"])
            assert len(precision[path.name]) == 6
            assert len([r for r in data if r["kind"] == "gradient"]) == 6*6*3*2
        if path.name.startswith("attention"):
            other = read(path.with_name(path.name.replace("attention", "gradient")))
            assert data[1]["docs"] == other[1]["docs"]
            assert len([r for r in data if r["kind"] == "attention"]) == 6*2*3*4
        if path.name.startswith("fp16_"):
            keys = ("reference_zero", "reference_finite_nonzero", "reference_inf")
            assert sum(data[1][k] for k in keys) == data[1]["pairs"] == 63488**2
            assert data[1]["swapped"] == path.name.endswith("1.jsonl.gz")
            assert len(data[2:-1]) == 3
            for r in data[2:-1]:
                assert sum(r[k] for k in keys) == r["mismatch"] == r["numerical"]+r["opposite_sign_zero"]
        if path.name.startswith("locality"):
            assert len(times) == 6*6*6*3
            assert all(len(t["samples"]) == 6 for t in times)
            lookup.update(x for r in data if r["kind"] == "check" for x in r["ids"])
        if path.name.startswith(("group", "paged", "decode", "vision", "shapes", "kv")):
            assert data[1]["external"] == REV and not data[1].get("smoke")
            checks = [r for r in data if r["kind"] == "check"]
            if path.name.startswith("group"):
                assert len(times) == 32 and len({t["seed"] for t in times}) == 16
                assert len(checks)*2 == sum(len(t["samples"]) for t in times)
                assert all(len(t["order"]) == 31 for t in times)
            elif path.name.startswith("paged"):
                assert len(times) == 32 and len(checks) == 16
                assert len({(tuple(t["totals"]), t["heads"], tuple(t["lengths"]), t["prep"])
                            for t in times}) == 32
            elif path.name.startswith("decode"):
                assert data[1]["revision"] == MODELS["tiny"][1]
                precision[path.name] = set(data[1]["docs"])
                assert len(precision[path.name]) == 8
                assert len(times) == 4*8*4 and len(checks) == 4*8*6
                assert all(len(t["order"]) == (11 if t["phase"] == "full" else 21) for t in times)
            elif path.name.startswith("kv"):
                assert data[1]["revision"] == MODELS["tiny"][1] and data[1]["corpus"] == "multi_news"
                precision[path.name] = set(data[1]["docs"])
                assert len(precision[path.name]) == 8
                assert len(times) == 16 + 6*8*2 and len(checks) == 100 + 6*8*14
                assert all(len(t["order"]) == dict(cross=31, op=21, full=11)[t["phase"]] for t in times)
            elif path.name.startswith("vision"):
                assert data[1]["weights"] == MODEL_HASH and data[1]["parquet"] == CORPUS_HASH
                assert data[1]["ids"] == indices(int(path.name.split(".")[0][-1]))
                images.update(x for group in data[1]["ids"] for x in group)
                assert len(times) == 4*10*6 and len(checks) == 4*10*20
                layouts = [r["sites"] for r in data if r["kind"] == "geometry"]
                assert len(layouts) == 4 and all(len(s) == 53 for s in layouts)
            elif path.name.startswith("shapes"):
                assert data[1]["weights"] == MODEL_HASH and data[1]["parquet"] == CORPUS_HASH
                ids = batches(int(path.name.split(".")[0][-1]))
                assert data[1]["ids"] == ids
                new_images.update(x for group in ids[1:] for x in group)
                setup_images.update(ids[0])
                assert len(times) == 9*(12*2+10) and len(checks) == 9*10*12
                assert len([r for r in data if r["kind"] == "operator"]) == 9*12*4
        if path.name.startswith("scan"):
            assert data[1]["sha"] == digest(folder / "releases.csv")
            assert sorted(len(r["samples"]) for r in times) == [16, 16, 31]
        if path.name.startswith("edges"):
            assert data[1]["sha"] == digest(folder / "edges.csv")
            assert len(times) == 1 and len(times[0]["samples"]) == 46
            assert len([r for r in data if r["kind"] == "check"]) == 4*46
        if path.name.startswith("versions"):
            assert sorted(len(r["samples"]) for r in times) == [4, 5, 16]
        if path.name.startswith("runtime_"):
            check_runtime(data, times)
        if path.name.startswith("diagnose"):
            assert data[1]["external"] == REV
            assert len(times) == 12 and all(len(t["order"]) == 31 for t in times)
            assert len([r for r in data if r["kind"] == "pad"]) == 6
        if path.name.startswith("stores"):
            assert len([r for r in data if r["kind"] == "probe" and r["exact"]]) == 12
        if path.name.startswith("scaled"):
            inventory = [r for r in data if r["kind"] == "launches"]
            assert len(inventory) == 26 and all(r["count"] > 0 for r in inventory)
            assert all(r["source"] == "cuGraphGetNodes" for r in inventory)
            assert len([r for r in data if r["kind"] == "pair_check" and r["exact"]]) == 6
            original = read(path.with_name(path.name.replace("scaled", "linear")))
            assert data[0]["seed"] == original[0]["seed"]
            for check in (r for r in original if r["kind"] == "scaled"):
                now, = [r for r in data if r["kind"] == "check" and
                        r["m"] == check["m"] and r["arm"] == check["arm"]]
                assert all(check[k] == now[k] for k in ("loose", "strict", "max_abs", "rel_l2"))
        awq = path.name.startswith("awq_")
        pad = path.name.startswith("pad_probe")
        tokens = path.name.startswith("tokens_")
        if path.parent.name in ("external", "extension", "budget", "fixed") or awq or pad or tokens:
            assert data[1]["rev"] == REV
            assert data[1]["harness"] == "347c8188ab124311ecf535f81c43a86533cde012"
            n = 3 if awq else 2 if pad else 1 if tokens else 6
            if path.parent.name == "extension":
                n = sum(r["entry"] == data[1]["entry"] for r in csv_rows(HERE / "extension.csv"))
            assert len([r for r in data if r["kind"] == "cost"]) == n
            assert len(times) + sum(r["kind"] == "failed" for r in data) == n
            for r in times:
                assert len(r["order"]) == 21 and len(r["checks"]["target"]) == 10
                for arm, checks in r["checks"].items():
                    assert r["valid"][arm] == (len(checks) == 10 and all(t["passed"] for t in checks))
    docs = [*folds.values(), *extra.values(), *precision.values()]
    assert len(images) == 320 and len(lookup) == 48
    assert len(new_images) == 320 and len(setup_images) == 32
    assert len(images | new_images | setup_images) == 672
    assert (images | new_images | setup_images).isdisjoint(x for row in indices(0, True) for x in row)
    assert len(set.union(*docs)) == sum(map(len, docs)) == 162
    assert set.union(*docs).isdisjoint(lookup)
    for task, n in {"reductions": 14, "linear": 6, "scaled": 6, "legacy": 24, "stores": 4, "ln": 1,
                    "versions": 3, "scan": 3, "edges": 1, "runtime_new": 20, "runtime_old": 20}.items():
        for i in (0, 1):
            assert records[f"{task}{i}.jsonl.gz"] == n, task
    if (folder / "cost_by_stage.csv").exists():
        stages = csv_rows(folder / "cost_by_stage.csv")
        assert sum(int(x["processes"]) for x in stages) == count
        assert sum(int(x["records"]) for x in stages) == sum(records.values())
        assert sum(int(x["intervals"]) for x in stages) == observations
        runs = csv_rows(folder / "runs.csv")
        assert len(runs) == len(records) == count
        assert {r["file"]: int(r["records"]) for r in runs} == records
        assert math.isclose(sum(float(r["elapsed_s"]) for r in stages), sum(float(r["elapsed_s"]) for r in runs))
    print(f"Verified {count} process logs, {sum(records.values())} timing batches, "
          f"{observations} timed intervals, {len(set.union(*docs))} model documents, "
          f"{len(lookup)} lookup documents, {len(images | new_images)} unique test images")


def check_extension(folder, cases, usable):
    original = {(r["entry"], r["index"]) for r in cases}
    new = csv_rows(HERE / "extension.csv")
    assert len(new) == len({(r["entry"], r["index"]) for r in new}) == 265
    assert sum(r["group"] == "short" for r in new) == 39
    assert sum(r["group"] == "omitted" and r["development"] == "False" for r in new) == 196
    assert {r["entry"] for r in new if r["group"] == "short"}.isdisjoint({k for k, _ in original})
    assert len(usable - {r["entry"] for r in new}) == 2
    for row in new:
        old = row["group"] == "omitted"
        assert (row["entry"] in usable) == old
        assert ((row["entry"], row["index"]) in original) == (old and row["development"] == "True")
        all_indices = [int(r["index"]) for r in new if r["entry"] == row["entry"]]
        if old:
            all_indices += [int(r["index"]) for r in cases if r["entry"] == row["entry"]]
        assert set(all_indices) == set(range(int(row["released"])))
    attempts = csv_rows(folder / "extension_costs.csv")
    assert len(attempts) == 3*265
    assert {(r["entry"], r["index"], int(r["run"])) for r in attempts} == {
        (r["entry"], r["index"], i) for r in new for i in range(3)}
    assert len(csv_rows(folder / "extension_tests.csv")) == 2*265
    assert len(csv_rows(folder / "extension_prs.csv")) == 2*40


def check_schedule(folder):
    jobs = csv_rows(HERE / "schedule.csv")
    traces = list((folder / "budget").glob("*.jsonl.gz"))
    assert len(jobs) == 24*len(POLICIES)
    assert len(traces) == len(jobs)*len(CACHES)
    assert {p.name for p in traces} == {filename(j, c) for j in jobs for c in CACHES}
    expected = {}
    for path in traces:
        records = read(path)
        for item in records:
            if item["kind"] != "time":
                continue
            signature = (item["entry"], item["index"])
            value = (item["seed"], [[a for a in row if a != "compile"] for row in item["order"]])
            expected.setdefault(signature, value)
            assert expected[signature] == value
    raw = csv_rows(folder / "ordered_costs.csv")
    assert len(raw) == 6*len(traces)
    outcomes = csv_rows(folder / "deadline_prs.csv")
    assert len(outcomes) == len(traces)*len(budget_report.BUDGETS)
    assert len(csv_rows(folder / "deadlines.csv")) == len(POLICIES)*len(CACHES)*len(budget_report.BUDGETS)
    for r in outcomes:
        if r["budget"] == "one":
            assert r["started"] == r["finished"] == "1" and r["overrun"] == "False"
        else:
            assert (float(r["paid_s"]) > float(r["budget"])) == (r["overrun"] == "True")
            assert int(r["started"]) - int(r["finished"]) in (0, 1)
        assert r["caught"] != "True" or (r["eventual"] == "True" and r["overrun"] == "False")


def check_matrix(folder):
    decisions = csv_rows(HERE / "exclusions.csv")
    cases = csv_rows(HERE / "matrix.csv")
    entries = {r["entry"] for r in decisions if r["decision"] == "included"}
    assert len(decisions) == 160 and len(cases) == 204 and len(entries) == 34
    assert entries == {r["entry"] for r in cases}
    assert len({e.split("/")[1] for e in entries}) == len(entries)
    assert len({e.split("/")[0] for e in entries}) == 7
    for entry in entries:
        for rank in ("size_rank", "rows_rank"):
            assert sorted(int(r[rank]) for r in cases if r["entry"] == entry) == list(range(6))
        for i in range(3):
            assert (folder / "external" / f"{entry.split('/')[1]}-{i}.jsonl.gz").exists()
    attempts = csv_rows(folder / "external_costs.csv")
    assert len(attempts) == len({(r["entry"], r["workload"], r["run"]) for r in attempts}) == 34*6*3
    assert sum(r["development"] == "True" for r in attempts) == 34*3
    coverage = csv_rows(folder / "external_coverage.csv")
    assert len(coverage) == 34 and {r["entry"] for r in coverage} == entries
    usable = {r["entry"] for r in coverage if r["eligible"] == "True"}
    check_extension(folder, cases, usable)
    check_schedule(folder)
    assert all((int(r["direct_valid"]) == 18) == (r["entry"] in usable) for r in coverage)
    checked = csv_rows(folder / "baseline_checks.csv")
    assert len(checked) == 3 * len(usable)
    assert {r["entry"] for r in checked} == usable
    assert Counter(r["mode"] for r in checked) == {k: len(usable) for k in ("preferred", "direct", "fastest")}
    primary = [r for r in checked if r["mode"] == "preferred" and r["admit"] == "True"]
    rotated = csv_rows(folder / "development_points.csv")
    assert len(rotated) == len(usable)*6
    reference = {r["entry"]: r for r in checked if r["mode"] == "preferred"}
    assert len([r for r in rotated if r["primary"] == "True"]) == len(usable)
    for row in rotated:
        if row["primary"] == "True":
            for k in ("admit", "harmful", "worst", "speedup", "repeat_admit"):
                assert row[k] == reference[row["entry"]][k]
    assert len(csv_rows(folder / "awq_order.csv")) == 3*2*3*3
    assert len(csv_rows(folder / "awq_decisions.csv")) == 3*2
    assert len(csv_rows(folder / "padding.csv")) == 2*3
    fixed = csv_rows(folder / "fixed_prs.csv")
    assert len(fixed) == 2*16
    assert {r["entry"] for r in fixed} == {r["entry"] for r in coverage if
                                         r["source"] == "pytorch" and r["eligible"] == "True"}
    assert len(csv_rows(folder / "fixed_tests.csv")) == 3*16*6
    token_rows = csv_rows(folder / "token_constants.csv")
    assert len(token_rows) == 72 and all(int(row["matched"]) == 768 for row in token_rows)
    assert sum(row["warmup"] == "False" for row in token_rows) == 63
    assert len(csv_rows(folder / "token_calls.csv")) == 2*3*24
    assert len(csv_rows(folder / "ao_order.csv")) == 3*(2+3+4)
    assert len(csv_rows(folder / "decisions.csv")) == 2*3*3*len(usable)
    assert len(csv_rows(folder / "alerts.csv")) == 4*6*len(primary)
    policies = csv_rows(folder / "policy.csv")
    assert len(policies) == 2*3*3*4*6
    distributions = csv_rows(folder / "random_policy.csv")
    for r in policies:
        assert math.isclose(float(r["detected"]) + float(r["missed"]), int(r["harmful"]), abs_tol=1e-6)
        assert 0 <= float(r["same_workload"]) <= float(r["detected"])
        assert float(r["false_alarm"]) <= int(r["admitted"]) - int(r["harmful"])
        if (r["mode"], r["gate"], r["harm"]) != ("preferred", "1.1", "1.2"):
            continue
        assert int(r["admitted"]) == len(primary)
        assert int(r["harmful"]) == sum(p["harmful"] == "True" for p in primary)
        if r["policy"] == "random":
            for key in ("detected", "same_workload", "false_alarm"):
                rows = [x for x in distributions if x["budget"] == r["budget"] and x["outcome"] == key]
                assert math.isclose(sum(float(x["probability"]) for x in rows), 1, abs_tol=1e-6)
                mean = sum(float(x["probability"])*int(x["count"]) for x in rows)
                assert math.isclose(mean, float(r[key]), abs_tol=1e-5)
    assert len(csv_rows(folder / "model_arms.csv")) == 32*5
    assert len(csv_rows(folder / "choices.csv")) == 16*(9+5)
    assert len(csv_rows(folder / "runtimes.csv")) == 4*2*(10*3+4)
    assert len(csv_rows(folder / "training.csv")) == 2*2*3*5
    assert len(csv_rows(folder / "gradients.csv")) == 2*2*3*6
    assert len(csv_rows(folder / "attention.csv")) == 2*2*3*4
    assert len(csv_rows(folder / "attention_control.csv")) == 8
    assert len(csv_rows(folder / "fp16_exhaustive.csv")) == 6
    assert len(csv_rows(folder / "rounding.csv")) == 2*5*3*4
    assert len(csv_rows(folder / "scoring.csv")) == 2*2*3*8
    assert len(csv_rows(folder / "tail_checks.csv")) == 2*4*6
    assert len(csv_rows(folder / "edge_checks.csv")) == 2*46
    assert len(csv_rows(folder / "edges.csv")) == 15*3
    assert len(csv_rows(folder / "release_timings.csv")) == 2*15*4
    assert len(csv_rows(folder / "locality.csv")) == 2*6*3*6*6
    assert len(csv_rows(folder / "paged.csv")) == 2*16*2
    assert len(csv_rows(folder / "decode.csv")) == 2*4*10
    assert len(csv_rows(folder / "kv_layout.csv")) == 2*100
    assert len(csv_rows(folder / "kv_model.csv")) == 2*6*14
    contrasts = csv_rows(folder / "kv_interactions.csv")
    assert len(contrasts) == 2*(16+2*6)
    assert all(int(r["pairs"]) == (31 if r["phase"] == "cross" else 8) for r in contrasts)
    assert len(csv_rows(folder / "vision.csv")) == 2*4*28
    assert len(csv_rows(folder / "group_norm.csv")) == 2*2*(2*7+4*8+19)
    assert len(csv_rows(folder / "per_shape.csv")) == 2*9*12*4
    assert len(csv_rows(folder / "shapes.csv")) == 2*9*12
    assert len(csv_rows(folder / "first_calls.csv")) == 2*2*108*5
    assert len(csv_rows(folder / "specializations.csv")) == 2*2*5
    assert len(csv_rows(folder / "amortization.csv")) == 2*2*3
    assert len(csv_rows(folder / "dot_check.csv")) == 12
    assert len(csv_rows(folder / "layer_graphs.csv")) == 2*6*2*2
    evidence.check(folder)
    print("Verified external sample, decision accounting and summary coverage")


def derive(folder):
    report.controls(folder)
    report.model_tables(folder)
    report.accounting(folder)
    model_report.tables(folder)
    mechanisms.tables(folder)
    group_report.tables(folder)
    shape_report.tables(folder)
    startup_report.tables(folder)
    paged_report.tables(folder)
    kv_report.tables(folder)
    external_report.tables(folder)
    fixed_report.tables(folder)
    literals.tables(folder)
    literals.repeated(folder)
    alarm.tables(folder)
    extension_report.tables(folder)
    probe_report.tables(folder)
    budget_report.tables(folder)


def regenerate(folder):
    with tempfile.TemporaryDirectory() as directory:
        tmp = Path(directory)
        for path in folder.rglob("*.jsonl.gz"):
            link = tmp / path.relative_to(folder)
            link.parent.mkdir(exist_ok=True, parents=True)
            link.symlink_to(path.resolve())
        for name in ("releases.csv", "published_h100.csv", literals.ARCHIVE):
            (tmp / name).symlink_to((folder / name).resolve())
        derive(tmp)
        generated = [p for p in tmp.glob("*.csv") if not p.is_symlink()]
        for p in generated:
            assert digest(p) == digest(folder / p.name), p.name
        print("Recomputed", len(generated), "summary CSVs, identical to archive")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--out", type=Path, default=RESULTS)
    cli.add_argument("--write", action="store_true", help="Update derived CSVs first")
    cli.add_argument("--recompute", action="store_true", help="Also compare a separate rebuild")
    args = cli.parse_args()
    if args.write:
        derive(args.out)
    check_rows(args.out)
    check_matrix(args.out)
    if args.recompute:
        regenerate(args.out)
