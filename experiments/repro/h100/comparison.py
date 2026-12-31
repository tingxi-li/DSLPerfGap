"""Device comparisons on matched inputs. No pooling or changes to admission rules."""
import csv
import gzip
import json
import math
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[2]


def read(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def gn_prefix(tables):
    """Pair all Git prefixes and retain changes outside the target kernel."""
    from collections import defaultdict
    datasets = []
    cfg = ("model", "size", "batch")
    for base in (ROOT / "merge/results/tables", tables):
        requests, launches, curves = {}, defaultdict(dict), {}
        for x in read(base / "gn_prefix_inputs.csv"):
            key = tuple(x[k] for k in (*cfg, "run", "request"))
            assert key not in requests
            requests[key] = (x["sources"], x["content"], x["sha"])
        for x in read(base / "gn_prefix_graphs.csv"):
            key = tuple(x[k] for k in (*cfg, "arm"))
            if x["arm"] not in ("stock", "git_old", "git_aa"):
                assert x["run"] not in launches[key]
                launches[key][x["run"]] = x
        for x in read(base / "gn_prefix_curves.csv"):
            key = tuple(x[k] for k in (*cfg, "prefix", "site", "effect"))
            assert key not in curves and (x["source"], x["phase"]) == ("git", "graph")
            runs = launches[(*key[:3], "git_" + x["effect"])]
            assert set(runs) == {"0", "1", "2"}
            curves[key] = dict(pct=x["pct"], lo=x["curve_lo"], hi=x["curve_hi"], outcome=x["curve"],
                               non_gn_changes=" ".join(r for r in sorted(runs) if runs[r]["other_same"] == "0"))
        assert len(curves) == 412 and len(requests) == 264
        datasets.append((requests, curves))
    (old_inputs, old), (new_inputs, new) = datasets
    assert old_inputs == new_inputs and old.keys() == new.keys()
    for key in old:
        row = dict(zip((*cfg, "prefix", "site", "effect"), key))
        for tag, data in (("a100", old), ("h100", new)):
            row.update({f"{tag}_{k}": v for k, v in data[key].items()})
        row["reversed"] = int({old[key]["outcome"], new[key]["outcome"]} == {"loss", "gain"})
        yield row


def radix(directory):
    """Align CUB settings and compare graph node descriptions within each GPU."""
    from collections import defaultdict

    def grouped(folder, study):
        settings, tests = {}, defaultdict(dict)
        nodes = defaultdict(lambda: defaultdict(dict))
        id_cols = ("panel", "run", "index")
        common = ("k", "o", "v", "first", "last", "descending", "n", "offset",
                  "input_hash", "output_hash")
        fields = common + (("entropy", "requested", "group") if study == "radix" else
                           ("source", "prefix_equal", "offset_equal"))
        for t in read(folder / f"{study}_checks.csv"):
            key = tuple(t[c] for c in id_cols)
            desc = {c: t[c] for c in fields}
            assert settings.setdefault(key, desc) == desc, key
            assert t["phase"] not in tests[key]
            flags = {"1": True, "0": False, "True": True, "False": False}
            tests[key][t["phase"]] = all([flags[t["valid"]], flags[t["intact"]]])
        for t in read(folder / f"{study}_nodes.csv"):
            key = tuple(t[c] for c in id_cols)
            seq = nodes[key][t["arm"]]
            j = int(t["ordinal" if study == "radix" else "j"])
            assert j not in seq
            seq[j] = tuple(t[c] for c in ("kind", "kernel", "grid", "block", "smem", "status"))
        assert set(nodes) == {k for k in settings if k[0] != "reported"}
        records = {}
        for key, desc in settings.items():
            phases = {"initial", "direct"} if key[0] == "reported" else {"initial", "direct", "captured", "graph"}
            assert tests[key].keys() == phases
            row = dict(checks=len(phases), valid=int(all(tests[key].values())))
            graphs = nodes.get(key, {})
            paired = set()
            for before, after in (("old", "new"), ("parent", "merge")):
                comparisons = []
                for arm in sorted(graphs):
                    if arm.split("_")[0] == before:
                        target = after + arm[len(before):]
                        assert target in graphs
                        paired.update((arm, target))
                        comparisons.append(graphs[arm] == graphs[target])
                row[before + "_pairs"] = len(comparisons)
                row[before + "_identical"] = sum(comparisons) if comparisons else ""
            assert paired == set(graphs) - {"aa"}
            records[key] = (dict(zip(id_cols, key), **desc), row)
        return records

    result = []
    for study, count in (("radix", 2124), ("scaled", 444)):
        baseline = grouped(ROOT / "merge/results/tables", study)
        local = grouped(directory, study)
        assert len(baseline) == count and baseline.keys() == local.keys()
        for key in sorted(baseline):
            args, a = baseline[key]
            other, h = local[key]
            assert args == other, (key, args, other)
            assert all(a[k] == h[k] for k in ("checks", "old_pairs", "parent_pairs"))
            row = dict(study=study, **args)
            for board, data in (("a100", a), ("h100", h)):
                row.update({f"{board}_{k}": v for k, v in data.items()})
            result.append(row)
    columns = list(dict.fromkeys(k for t in result for k in t))
    return [{key: r.get(key, "") for key in columns} for r in result]


def transfer(directory):
    a100 = read(ROOT / "transfer/results/tables/primary.csv")
    h100 = read(directory / "tables/primary.csv")
    assert len(a100) == len(h100) == 11
    paired = []
    for a, h in zip(a100, h100, strict=True):
        k = h["case"]
        item = dict(case=k, role={"flash": "retest", "goai": "negative"}.get(k, "additional"))
        for field in ("case", "pr", "repo", "a", "b", "pair", "method", "scope"):
            assert a[field] == h[field], (k, field)
            item[field] = h[field]
        for field in ("stable", "component", "native_prediction", "reversal",
                      "native_A", "native_B", "native_I", "native_I_lo", "native_I_hi"):
            item["a100_" + field] = a[field]
            item["h100_" + field] = h[field]
        paired.append(item)
    return paired


def records(path):
    with gzip.open(path, "rt") as stream:
        return [r for r in map(json.loads, stream) if r["kind"] in ("time", "failed")]


def cross(directory):
    """Compare only the 21 fixed endpoint pairs and their original settings."""
    def matched(name, n, fields):
        filename = f"cross_{name}.csv"
        a, h = (read(p / filename) for p in (ROOT / "merge/results/tables", directory))
        assert len(a) == len(h) == n
        for left, right in zip(a, h, strict=True):
            for k in fields:
                assert left[k] == right[k], (name, k, left[k], right[k])
            yield left, right

    times = list(matched("times", 390, ("dataset", "index", "run", "seed", "order")))
    cells = list(matched("cells", 130, ("dataset", "study", "id", "pr", "index", "original", "params")))
    assert len({(r["dataset"], r["index"]) for _, r in cells}) == 130
    assert {(r["dataset"], r["index"], r["run"]) for _, r in times} == {
        (r["dataset"], r["index"], k) for _, r in cells for k in "012"}
    result = []
    fields = ("dataset", "study", "pr", "id", "loss", "gain", "eligible", "excluded",
              "n_factors", "loss_index", "gain_index")
    for a, h in matched("pairs", 21, fields):
        row = {k: h[k] for k in fields}
        for device, r in (("a100", a), ("h100", h)):
            for prefix in ("", "adjusted_"):
                ok = (r[prefix+"loss_state"], r[prefix+"gain_state"]) == ("loss", "gain")
                assert int(r[prefix+"replicated"]) == ok
                for field in ("loss_state", "gain_state", "replicated", "any_scalar", "restored"):
                    row[device+"_"+prefix+field] = r[prefix+field]
        result.append(row)
    return result


def probes(directory):
    """Match all retained preflight inputs, including those without timings."""
    def by_input(path):
        rows = [r for r in read(path / "preflight.csv")
                if (r["study"], r["pr"]) != ("history", "1174")]
        indexed = {(r["study"], r["url"], r["index"]): r for r in rows}
        assert len(rows) == len(indexed)
        return indexed

    old, current = (by_input(p) for p in (ROOT / "merge/results/tables", directory))
    assert old.keys() == current.keys()
    result = []
    for key, h in current.items():
        a = old[key]
        item = {}
        for field in ("study", "pr", "url", "family", "index", "name", "dev"):
            assert a[field] == h[field], (key, field)
            item[field] = h[field]
        for field in ("valid", "status", "old", "new", "pair", "pair_exact"):
            item["a100_" + field] = a[field]
            item["h100_" + field] = h[field]
        item["valid_change"] = int(h["valid"]) - int(a["valid"])
        result.append(item)
    return result


def released(directory):
    """Pair each PR once and retain the two screening decisions explicitly."""
    old = ROOT / "merge/results/tables"
    def index(path, unit):
        rows = [r for r in read(path / (unit + ".csv")) if r["study"] == "cohort"]
        keyed = {(r["url"], r.get("index", "")): r for r in rows}
        assert len(rows) == len(keyed)
        return keyed

    a, h = (index(p, "prs") for p in (old, directory))
    earlier, current = (index(p, "pairs") for p in (old, directory))
    assert a.keys() == h.keys() and len(h) == 60
    assert earlier.keys() == current.keys() and len(current) == 642
    for k, row in current.items():
        assert all(earlier[k][f] == row[f] for f in ("id", "name", "dev"))
    compared = []
    for k, row in h.items():
        item = {}
        for field in ("id", "project", "pr", "operation", "url", "dev_index", "n"):
            assert a[k][field] == row[field], (k, field)
            item[field] = row[field]
        for field in ("complete", "primary", "dev_gain", "n_held", "n_harm_held", "harm", "harm2"):
            item["a100_" + field] = a[k][field]
            item["h100_" + field] = row[field]
        item["both_admitted"] = int(a[k]["primary"] == row["primary"] == "1")
        compared.append(item)
    return compared


def frontier(directory):
    """Pair the 174 selected PRs and distinguish independent from common gates."""
    def selected(folder):
        trials = read(folder / "frontier_inventory.csv")
        assert len(trials) == 175
        assert [(t["frame"], t["pr"]) for t in trials if t["selected"] == "0"] == [("E", "20331")]
        rows = {t["url"]: t for t in trials if t["selected"] == "1"}
        assert len(rows) == 174
        summary, = [v for v in read(folder / "frontier_counts.csv") if v["subset"] == "inventory"]
        kept = [r for r in rows.values() if r["admitted"] == "1"]
        assert sum(r["eligible"] == "1" for r in rows.values()) == int(summary["eligible"])
        assert len(kept) == int(summary["admitted"])
        for key, field in (("n", "queries"), ("harm", "harm"), ("losses", "inputs")):
            assert sum(int(r[key]) for r in kept) == int(summary[field])
        return rows

    a, h = selected(ROOT / "merge/results/tables"), selected(directory)
    assert a.keys() == h.keys()
    rows = []
    for url, p in a.items():
        q = h[url]
        item = {}
        for field in ("frame", "identifier", "url", "repository", "pr", "op", "mode"):
            assert p[field] == q[field], (url, field)
            item[field] = p[field]
        for device, r in (("a100", p), ("h100", q)):
            status = ("ineligible" if r["eligible"] == "0" else "below_gate" if r["admitted"] == "0"
                      else "confirmed" if r["harm"] == "1" else "no_confirmation")
            assert r["state"] == status
            for field in ("eligible", "admitted", "state", "score", "n", "losses"):
                item[device + "_" + field] = r[field]
            item[device + "_confirmed"] = int(status == "confirmed")
        item["both_admitted"] = int(p["admitted"] == q["admitted"] == "1")
        if item["both_admitted"]:
            assert p["n"] == q["n"]
        rows.append(item)
    return rows


def workloads(results):
    """Use the complete design to check identities before comparing held inputs."""
    from experiments.merge.result_index import workload

    def keyed(rows):
        items = {(r["frame"], str(r["identifier"]), str(r["index"])): r for r in rows}
        assert len(items) == len(rows) == 2367
        return items

    a = keyed(read(ROOT / "merge/results/tables/workload_index.csv"))
    h = keyed(list(workload(results / "tables", results)))
    assert a.keys() == h.keys()
    paired = []
    for key, old in a.items():
        new = h[key]
        record = {}
        for field in ("frame", "identifier", "url", "pr", "op", "index", "dev", "phase",
                      "selected", "stratum", "parameters", "name", "plan"):
            assert old[field] == str(new[field]), (key, field)
            record[field] = old[field]
        for device, row in (("a100", old), ("h100", new)):
            included = int(row["in_denominator"])
            assert included == int(str(row["selected"]) == str(row["admitted"]) == "1"
                                   and str(row["dev"]) == "0")
            if included:
                assert int(row["confirmed"]) == (min(float(row["lo1"]), float(row["lo2"])) > 1.20)
            for k in ("eligible", "admitted", "in_denominator", "state"):
                record[device+"_"+k] = row[k]
            for k in ("confirmed", "plus2", "joint", "joint2"):
                record[device+"_"+k] = row[k] if included else ""
            for mode in "012":
                for k in ("old_us", "new_us", "ratio", "lo", "hi"):
                    record[device+"_"+k+mode] = row.get(k+mode, "")
        record["both_in_denominator"] = int(all(int(t["in_denominator"]) for t in (old, new)))
        paired.append(record)
    return paired


def framework(directory):
    """Match both execution modes of the 40-change follow-up, with its own dev gate."""
    def panel(folder):
        changes = [r for r in read(folder / "framework_changes.csv") if r["gate"] == "dev"]
        info = {(r["pr"], r["phase"]): r for r in changes}
        assert len(info) == len(changes) == 80
        rows = read(folder / "framework_inputs.csv")
        inputs = {(r["pr"], r["phase"], r["index"]): r for r in rows}
        assert len(inputs) == len(rows) == 1800
        for key, meta in info.items():
            cells = [r for k, r in inputs.items() if k[:2] == key]
            dev, = [r for r in cells if r["dev"] == "1"]
            held = [r for r in cells if r["core"] == "1" and r["dev"] == "0"]
            assert len(held) == 16 and key[1] in {"direct", "graph"}
            complete = all(r["valid"] == "1" for r in [dev, *held])
            assert int(meta["complete"]) == complete
            assert int(meta["primary"]) == (complete and 1 / float(dev["ratio0"]) >= 1.10)
            if complete:
                assert int(meta["harmful_inputs"]) == sum(int(r["harmed"]) for r in held)
                assert int(meta["harm"]) == any(r["harmed"] == "1" for r in held)
        return info, inputs

    a, x = panel(ROOT / "merge/results/tables")
    h, y = panel(directory)
    assert x.keys() == y.keys() and a.keys() == h.keys()
    pairs = []
    for key, lhs in x.items():
        rhs = y[key]
        old, new = a[key[:2]], h[key[:2]]
        item = {}
        for field in ("project", "url", "kind"):
            assert old[field] == new[field]
            item[field] = old[field]
        design = list(lhs)[:list(lhs).index("timed")]
        assert list(rhs)[:list(rhs).index("timed")] == design
        for field in design:
            assert lhs[field] == rhs[field], (key, field)
            item[field] = lhs[field]
        for dev, gate, r in (("a100", old, lhs), ("h100", new, rhs)):
            included = gate["primary"] == r["core"] == "1" and r["dev"] == "0"
            item[dev + "_complete"] = gate["complete"]
            item[dev + "_admitted"] = gate["primary"]
            item[dev + "_in_denominator"] = int(included)
            if included:
                assert int(r["harmed"]) == (min(float(r["lo1"]), float(r["lo2"])) > 1.20)
            item[dev + "_confirmed"] = r["harmed"] if included else ""
            for field in ("valid", "error", "ratio0", "ratio1", "ratio2", "lo1", "lo2"):
                item[dev + "_" + field] = r[field]
        item["both_in_denominator"] = min(item["a100_in_denominator"], item["h100_in_denominator"])
        pairs.append(item)
    return pairs


def describe(row):
    if row["kind"] == "failed":
        return dict(valid=0, pairs=0, checks=0, old_us="", new_us="", new_over_old="")
    x, y = (row["samples"][k] for k in ("old", "new"))
    assert len(x) == len(y) == len(row["order"]) == 31
    assert all(math.isfinite(t) and t > 0 for t in x + y)
    assert all(sorted(seq) == ["new", "old"] for seq in row["order"])
    checks = row["checks"] + row["baseline_checks"]
    ok = all(c["passed"] for c in checks)
    assert ok == row["valid"]
    return dict(valid=int(ok), pairs=len(x), checks=len(checks),
                old_us=median(x) if ok else "", new_us=median(y) if ok else "",
                new_over_old=median(b / a for a, b in zip(x, y)) if ok else "")


def cohort(results, inventory):
    matched = []
    for entry in inventory:
        if entry["arm"] != "cohort" or not entry["in_a100"]:
            continue
        rel = Path("cohort") / (entry["job"] + ".jsonl.gz")
        old = records(ROOT / "merge/results" / rel)
        new = records(results / rel)
        def key(r):
            return r["id"], r["run"], r["index"]
        a100 = {key(r): r for r in old}
        assert len(a100) == len(old)
        for pos, h in enumerate(new):
            a = a100.get(key(h))
            fields = ("workload", "seed", "phase", "order")
            same = bool(a and pos < len(old) and key(old[pos]) == key(h)
                        and all(a.get(k) == h.get(k) for k in fields))
            item = dict(job=entry["job"], id=h["id"], run=h["run"], position=pos,
                        index=h["index"], workload=h.get("workload", ""), seed=h.get("seed", ""),
                        same_schedule=int(same), same_count=int(len(new) == len(old)))
            for gpu, row in (("a100", a), ("h100", h)):
                item.update({gpu + "_" + k: v for k, v in describe(row or {"kind": "failed"}).items()})
            matched.append(item)
    return matched


if __name__ == "__main__":
    dest = ROOT / "results/NVIDIA_H100_PCIe/transfer"
    assert transfer(dest) == read(dest / "compare.csv")
    print("11 transfer comparisons agree with both sets of primary estimates")
