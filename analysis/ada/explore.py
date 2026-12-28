"""Build the self-contained Chinese Ada explorer from the released CSVs."""
from argparse import ArgumentParser
from collections import Counter
import csv
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RESULTS = ROOT / "experiments/ada/results"
PREFIX = "rtx6000_ada_"
SIDES = ("a100_", PREFIX)
BOARDS = ("a100", "gpu0", "gpu1", "gpu2", "gpu3")
SCOPE = ROOT / "experiments/transfer/results/tables/scope.csv"


def read(file):
    with file.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def index(rows, fields):
    data = {tuple(r[k] for k in fields): r for r in rows}
    assert len(rows) == len(data)
    return data


def number(v):
    if not v:
        return None
    f = float(v)
    assert math.isfinite(f)
    return f


def isolation_data(root):
    tables = root / "tables"
    files = ["host_windows", "host_replays", "host_watch"]
    windows, links, watch = (read(tables / f"{f}.csv") if (tables / f"{f}.csv").exists() else [] for f in files)
    if links:
        traces = index(read(tables / "traces.csv"), ["monitor"])
        assert len(index(links, ("excluded", "path"))) == len(links)
        for q in links:
            assert (q["excluded"],) not in traces
            valid = traces[q["replacement"],]
            assert valid["uuid"] == q["uuid"] and valid["gpu"] == q["gpu"]
            assert int(q["end_ns"]) < int(valid["start_ns"])
            assert all(q[k] == valid[k.removeprefix("replacement_")] for k in q if k.startswith("replacement_"))
            hits = [w["window"] for w in windows if int(w["end_ns"]) > int(q["start_ns"])
                    and int(w["start_ns"]) < int(q["end_ns"])]
            assert hits == q["windows"].split()
        for t in traces.values():
            assert t["foreign_compute"] == "0"
            assert all(int(t["start_ns"]) >= int(w["end_ns"]) or int(t["end_ns"]) <= int(w["start_ns"])
                       for w in windows)
    return dict(windows=windows, links=links, watch=watch)


def clock_data(root):
    """Match out-of-profile attempts to accepted sessions on the same board."""
    folder = root / "tables"
    if not (folder / "interrupted.csv").exists():
        return []
    kinds = {"memory_clock", "memory_clock_in_process", "power_cap", "power_cap_before_launch"}
    active = index(read(folder / "traces.csv"), ["monitor"])
    rows = {}
    for r in read(folder / "interrupted.csv"):
        if r["reason"] not in kinds:
            continue
        assert (r["tag"],) not in active
        trace = active[r["replacement"],]
        assert trace["gpu"] == r["gpu"] and trace["uuid"] == r["uuid"]
        assert trace["foreign_compute"] == "0" and trace["busy_mem_mhz"] in ("", "9501")
        item = dict(gpu=r["gpu"], reason=r["reason"], panel=r["panel"], stage=r["stage"],
                    mem=r["mem"], tag=r["tag"], replacement=r["replacement"],
                    samples=trace["samples"], busy=trace["busy_samples"])
        assert rows.setdefault(r["tag"], item) == item
    return list(rows.values())


def data(root, *, preview=False):
    def table(name, optional=False):
        path = root / "tables" / (name + ".csv")
        return [] if optional and preview and not path.exists() else read(path)

    def numeric(row, keys, prefix=""):
        return [number(row[prefix + k]) for k in keys.split()]

    hw = table("hardware")
    if not preview:
        assert all(0 < int(q["hw_busy"]) <= int(q["registered_hw"]) and
                   0 < int(q["busy_samples"]) <= int(q["samples"]) for q in hw)
    boards = {r["uuid"]: int(r["gpu"]) for r in hw}
    assert set(boards.values()) == set(range(4))
    studies = table("primary_changes")
    pr = {r["url"]: i for i, r in enumerate(studies)}
    repeated = index(table("replica_changes", True), ["url"])
    repeats = index(table("replica_inputs", True), ["url", "index"])
    evidence = root / "tables/replica_boundaries.csv"
    boundary = index(read(evidence), ["url", "index", "gpu", "run"]) if evidence.exists() else {}
    fixed = index(table("fixture_inputs", True), ["frame", "pr", "index"])
    pr_data, pairs = [], []
    for r in studies:
        other = repeated.get((r["url"],))
        pr_data.append(dict(url=r["url"], pr=r["pr"], repo=r["url"].split("/")[4], op=r["op"], f=r["frame"],
                            gate=[r[p + "state"] for p in SIDES], speed=[number(r[p + "speed0"]) for p in SIDES],
                            reason=[r[p + "failed"] for p in SIDES],
                            replays=[other[f"state{g}"] for g in range(4)] if other else []))
    cases = index([q for q in table("ada_workloads") if q["dev"] == "0" and q["selected"] == "1"], ["url", "index"])
    for r in table("primary_inputs"):
        coord = r["url"], r["index"]
        case = cases.pop(coord)
        assert r["frame"] == case["frame"] and r["pr"] == case["pr"]
        extra = repeats.get(coord)
        fixed_input = fixed.get((r["frame"], r["pr"], r["index"]))
        item = dict(id=pr[r["url"]], i=int(r["index"]), name=case["name"], params=case["parameters"],
                    phase=case["phase"], g=boards.get(case.get("uuid", "")),
                    common=int(r["common"]), frozen=int(r["frozen"]), both=int(r["both_admitted"]),
                    screen=[number(r[p + "ratio0"]) for p in SIDES],
                    state=[r[p + "raw_label"] for p in SIDES], why=[r[p + "status"] for p in SIDES],
                    x=numeric(r, "ratio1 ratio2 lo1 hi1 lo2 hi2 delta1 delta2", "a100_"),
                    y=numeric(r, "ratio1 ratio2 lo1 hi1 lo2 hi2 delta1 delta2", PREFIX))
        if extra:
            bounds = ("ratio1", "ratio2", "lo1", "hi1", "lo2", "hi2")
            item["replays"] = [[extra[f"label{g}"], *(number(extra[f"{k}_gpu{g}"]) for k in bounds)]
                               for g in range(4)]
            if item["g"] is not None:
                assert item["replays"][item["g"]] == [item["state"][1], *item["y"][:6]], coord
            if extra["frozen"] == "1":
                assert item["frozen"] and all(w[0] in ("gain", "loss", "other") for w in item["replays"])
                for result, r1, r2, low1, high1, low2, high2 in item["replays"]:
                    assert 0 < low1 <= r1 <= high1 and 0 < low2 <= r2 <= high2
                    assert (result == "loss") == (min(low1, low2) > 1.2)
                    worst = max(high1, high2)
                    assert (result == "gain") == (worst <= 1 / 1.1 if r["frame"] in "ABCDEF" else worst < 1 / 1.1)
                assert int(extra["loss"]) == sum(w[0] == "loss" for w in item["replays"])
                assert int(extra["gain"]) == sum(w[0] == "gain" for w in item["replays"])
                if not preview and 0 < int(extra["loss"]) < 4:
                    item["blocks"] = []
                    for g, replay in enumerate(item["replays"]):
                        for h in (1, 2):
                            q = boundary.pop((*coord, str(g), str(h)))
                            assert q["ada"] == replay[0] and int(q["first"]) == int(g == item["g"])
                            assert float(q["lo"]) == replay[2*h + 1] == float(q["new_us"]) / float(q["old_us"])
                            assert (int(q["above"]) >= 21) == (float(q["lo"]) > 1.2)
                            assert q["foreign_compute"] == "0"
                            item["blocks"].append(q)
        if fixed_input:
            item["fixed"] = [fixed_input["fixed_raw_label"], *numeric(fixed_input, "ratio1 ratio2", "fixed_")]
        pairs.append(item)
    assert not cases and len(pr) == len(pr_data) == 174 and len(pairs) == 2158
    if not preview:
        assert not boundary
        assert len(repeats) == len(pairs) and len(repeated) == len(pr_data) and all("replays" in p for p in pairs)
    matched = []
    held = {(p["id"], p["i"]): p for p in pairs}
    for r in table("held_pairs"):
        idx, a, b = pr[r["url"]], int(r["a"]), int(r["b"])
        left, right = held[idx, a], held[idx, b]
        assert left["common"] and right["common"] and left["both"] == right["both"]
        assert int(r["frozen"]) == left["frozen"] == right["frozen"]
        for j, side in enumerate(SIDES):
            assert (left["state"][j], right["state"][j]) == (r[side + "label_a"], r[side + "label_b"])
        matched.append(dict(id=idx, a=a, b=b, field=r["coordinate"], dim=r["dimension"], x=r["x"], y=r["y"],
                            stable=[int(r[s + "stable_reversal"]) for s in SIDES],
                            higher=[r[s + "certified_higher"] for s in SIDES],
                            bounds=[number(r[s + "lower"]) for s in SIDES]))
    assert len(matched) == len(index(matched, ("id", "a", "b"))) > 0
    # Keep all public origins even when several edits reach the same target.
    origins, settings, edges = {}, {}, []
    for r in table("device_neighbors"):
        if r["primary"] == "1":
            assert origins.setdefault(r["pr"], r["url"]) == r["url"]
    for r in table("neighbor_edits"):
        item = {k: r[k] for k in ("pr", "axis", "phase", "actions", "kind")}
        for k in ("origin", "target", "before", "after", "unit"):
            item[k] = int(r[k])
        item["printed"] = number(r["published"])
        item["passed"] = int(r[PREFIX + "replay"])
        assert r["a100_replay"] == "1"
        for k in ("reversal", "joint_reversal"):
            item[k] = [int(r[s + k]) for s in SIDES]
        for pos, label, params in (("origin", "base_", "public_parameters"), ("target", "edit_", "edited_parameters")):
            key = r["pr"] + ":" + r[pos]
            q = dict(params=r[params], timing=[
                [r[s + label + "status"], *numeric(r, "ratio lo hi", s + label)] for s in SIDES])
            assert settings.setdefault(key, q) == q
        edges.append(item)
    assert len(origins) == 17 and len(settings) == 2455
    assert len(edges) == len(index(edges, ("pr", "origin", "target"))) == 2422
    assert len({(r["pr"], r["target"]) for r in edges}) == 2284
    if not preview:
        assert len(repeated) == len(pr) and len(repeats) == len(pairs)
    summary = table("primary_summary")
    for field, population in (("frozen", "ada_frozen"), ("common", "ada_common"), ("both", "ada_both_admitted")):
        subset = [r for r in pairs if r[field]]
        record, = (r for r in summary if r["population"] == population)
        assert len(subset) == int(record["inputs"])
        assert len({q["id"] for q in subset}) == int(record["prs"])
        assert sum(q["state"][1] == "loss" for q in subset) == int(record["confirmed_inputs"])
    scopes = read(SCOPE)
    labels = table("transfer_labels")
    tests = list(dict.fromkeys(r["test"] for r in labels))
    judgements = index(labels, ["case", "test"])
    projects = []
    for r in scopes:
        name = r["case"]
        role = judgements[name, tests[0]]["role"]
        project = dict(id=name, role=role, repo=r["repo"], url=r["url"], pr=r["pr"], op=r["op"])
        project["labels"] = [[judgements[name, test][g] for g in BOARDS] for test in tests]
        projects.append(project)
    measured = []
    for q in table("transfer_inputs"):
        measured.append(dict(id=q["case"], i=int(q["index"]), panel=q["panel"], scope=q["scope"],
                             m=q["m"], length=q["length"], extent=q["extent"],
                             timings=[[q[g + "_ratio_state"], *numeric(q, "ratio ratio_lo ratio_hi", g + "_")]
                                      for g in BOARDS]))
    assert len(projects) == 11 and len(measured) == 342 and len(tests) == 4
    assert Counter(q["role"] for q in projects) == dict(additional=9, negative=1, retest=1)
    models = table("model_changes", True)
    if not preview:
        assert Counter(q["panel"] for q in models) == dict(models=281, later_models=314)
    assert len(index(models, ("panel", "fingerprint"))) == len(models)
    checks = [t for t in table("screening_summary", True) if t["panel"] == "all"]
    if not preview:
        assert len(index(checks, ("cohort", "screen", "validation", "unit", "rule"))) == 6 * 18
    return dict(summary=summary, changes=pr_data, pairs=pairs, hardware=hw, tests=tests, cases=projects, models=models,
                isolation=isolation_data(root), clocks=clock_data(root),
                alarms=checks, matched=matched, origins=origins, settings=settings, edits=edges,
                intervals=measured, panels=table("board_coverage", True), transitions=table("board_transitions", True),
                replicas=table("replica_summary", True), revision=(root / "revision.txt").read_text().strip())


def build(root, dest, *, preview=False):
    if preview and dest.resolve().is_relative_to(ROOT):
        raise ValueError("Use a scratch directory outside the repository for preview builds")
    payload = json.dumps(data(root, preview=preview), ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    template = (HERE / "explorer.html").read_text(encoding="utf-8")
    parts = dict(css=(HERE / "explorer.css").read_text(encoding="utf-8"),
                 js=(HERE / "explorer.js").read_text(encoding="utf-8"),
                 data=payload.replace("<", "\\u003c"))
    for k, source in parts.items():
        token = "%%" + k + "%%"
        assert template.count(token) == 1
        template = template.replace(token, source)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(template, encoding="utf-8")
    print(dest, dest.stat().st_size, "bytes")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=RESULTS)
    parser.add_argument("--out", type=Path, default=ROOT / "work/ada-675.html")
    parser.add_argument("--preview", action="store_true", help="Allow intermediate captures outside the repository")
    args = parser.parse_args()
    build(args.results, args.out, preview=args.preview)

