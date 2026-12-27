"""Descriptive timing sensitivity with a common multiplicity budget for all PRs."""
from collections import Counter
from math import isfinite
from statistics import median

from .build import RESULTS
from .design import read
from .frontier import LEGACY, PRIMARY, ROOT, TARGETS
from .graph_report import by
from .ledger import CODE, COUNT
from .stats import data, lower_rank, pair, write_csv

EARLY = {f: name for name, f in CODE.items()}
LATE = dict(zip("IJKLM", (9, 20, 8, 7, 8)))
ALL = {**EARLY, **TARGETS}
CONDITIONS = ("primary", "joint", "joint2", "screened", "halves", "orders",
              "both", "crossed", "simultaneous", "control", "control_joint")


def row_key(v):
    return v["frame"], str(v["identifier"]), int(v["index"])


def planned(dest):
    keys = set()
    for stem in ("pairs", "native_cells", "replication/pairs"):
        for p in read(dest/(stem+".csv")):
            if int(p["dev"]):
                continue
            key = CODE[p["study"]], p["id"], int(p["index"])
            assert key not in keys
            keys.add(key)
    for f, name in TARGETS.items():
        matches = [p for p in read(dest/(name+"_cells.csv"))
                   if p["phase"] == PRIMARY[f] and p.get("relation", "primary") == "primary"
                   and not int(p["dev"]) and int(p["core"])]
        assert len(matches) == LATE[f]*16 and set(Counter(p["pr"] for p in matches).values()) == {16}
        for p in matches:
            key = f, p["pr"], int(p["index"])
            assert key not in keys
            keys.add(key)
    assert Counter(f for f, _ in {(f, i) for f, i, _ in keys}) == {**COUNT, **LATE}
    assert len(keys) == 2170
    return keys


def raw(root, keys, run):
    known = {}
    for f, name in ALL.items():
        candidates = sorted({i for g, i, j in keys if f == g})
        names = ["ort"] if f == "J" else candidates
        for identifier in names:
            path = root/name/f"{identifier}-{run}.jsonl.gz"
            for entry in data(path):
                if entry["kind"] != "time" or f not in LEGACY and entry["phase"] != PRIMARY[f]:
                    continue
                assert int(entry["run"]) == run
                i = str(entry["id" if f in LEGACY else "pr"])
                assert i == identifier or f == "J"
                key = f, i, int(entry["index"])
                if key not in keys:
                    continue
                assert key not in known
                known[key] = entry
    assert known.keys() == keys, (keys-known.keys(), known.keys()-keys)
    return known


def statistic(z, rank, arm="new"):
    samples, order = z["samples"], z["order"]
    a, b = samples["old"], samples[arm]
    assert all(sorted(v) == sorted(samples) for v in order)
    assert len(a) == len(b) == len(order) == 31 and 1 <= rank <= 16
    assert all(isfinite(x) and x > 0 for t in (a, b) for x in t)
    before = [v.index("old") < v.index(arm) for v in order]
    ratio = [y/x for x, y in zip(a, b)]
    inc = [y-x for x, y in zip(a, b)]
    def section(flag):
        vs = [r for r, d in zip(ratio, before) if d == flag]
        return median(vs) if vs else None
    return dict(**pair(a, b), joint_lo=sorted(ratio)[rank-1], floor=sorted(inc)[rank-1],
                above=sum(r > 1.20 for r in ratio), start=median(ratio[:15]), end=median(ratio[-15:]),
                n_first=sum(before), first=section(True), second=section(False))


def decisions(values, controls):
    assert len(values) == 3 and len(controls) in (0, 2)
    held = values[1:]
    def pass_all(keys):
        return all(t[k] is not None and t[k] > 1.20 for t in held for k in keys)
    primary = pass_all(["lo"])
    joint = pass_all(["joint_lo"])
    joint2 = joint and min(t["floor"] for t in held) > 2
    orders = pass_all(["first", "second"])
    halves = pass_all(["start", "end"])
    screened = values[0]["lo"] > 1.2
    assert not joint or primary
    return dict(primary=int(primary), joint=int(joint), joint2=int(joint2),
                screened=int(primary and screened), halves=int(primary and halves),
                orders=int(primary and orders), both=int(primary and halves and orders),
                crossed=int(joint2 and halves and orders), simultaneous=int(joint2 and halves and orders and screened),
                control=int(all(c["lo"] > 1.20 for c in controls)) if controls else None,
                control_joint=int(all(c["joint_lo"] > 1.20 for c in controls)) if controls else None)


def inputs(root, dest, total):
    items = read(dest/"confirmation_inputs.csv")
    native = {(v["id"], int(v["index"]), int(v["run"])): v for v in read(dest/"native_measurements.csv")}
    keys = {row_key(t) for t in items}
    assert len(keys) == len(items) and keys <= total
    record = [raw(root, keys, run) for run in range(3)]
    rank = lower_rank(31, 4*len(total))
    assert rank == 4
    for p in items:
        key = row_key(p)
        f, i, j = key
        stats = []
        controls = []
        v = {k:p[k] for k in ("frame", "url", "identifier", "pr", "selected", "op", "mode", "index")}
        v.update(planned=len(total), count=4*len(total), rank=rank)
        for run, source in enumerate(record):
            z = source[key]
            t = statistic(z, rank)
            for attr in ("ratio", "delta", "old_us", "lo", "hi", "delta_lo"):
                ref = p[attr+str(run)]
                if not ref:
                    assert f == "E" and attr == "delta_lo"
                    ref = native[i, j, run][attr]
                assert float(ref) == t[attr], (key, run, attr, ref, t[attr])
            stats.append(t)
            v.update({k+str(run): x for k, x in t.items()})
            if f in LATE and run:
                c = statistic(z, rank, arm="aa")
                controls.append(c)
                v.update({"aa_"+k+str(run): c[k] for k in ("ratio", "lo", "joint_lo")})
        labels = decisions(stats, controls)
        assert labels["primary"] == int(p["harmed"])
        assert not labels["joint2"] or int(p["harm2"])
        assert labels["joint"] == (min(t["above"] for t in stats[1:]) >= 32-rank)
        yield dict(**v, **labels)


def summarize(items):
    by_pr = []
    for (frame, url), values in by(items, ("frame", "url")).items():
        s, = {int(t["selected"]) for t in values}
        p = dict(frame=frame, url=url, pr=values[0]["pr"], selected=s, n=len(values))
        for k in CONDITIONS:
            observed = [t for t in values if t[k] is not None]
            p[k] = sum(t[k] for t in observed) if observed else None
        by_pr.append(p)
    for name in ("inventory", "early", "review", *ALL):
        if name in ALL:
            group = [p for p in by_pr if p["frame"] == name]
        else:
            frames = ALL if name == "inventory" else LEGACY if name == "early" else LATE
            group = [p for p in by_pr if p["selected"] and p["frame"] in frames]
        assert len({p["url"] for p in group}) == len(group)
        for k in CONDITIONS:
            observed = [p for p in group if p[k] is not None]
            yield dict(subset=name, rule=k, admitted=len(observed), n=sum(p["n"] for p in observed),
                       harm=sum(p[k] > 0 for p in observed), cells=sum(p[k] for p in observed))


def main(root=RESULTS, dest=ROOT):
    cells = list(inputs(root, dest, planned(dest)))
    summary = list(summarize(cells))
    check = {p["subset"]: p for p in read(dest/"frontier_counts.csv")}
    for v in summary:
        if v["rule"] == "primary":
            src = check[v["subset"]]
            assert all(v[x] == int(src[y]) for x, y in zip(
                ("admitted", "n", "harm", "cells"), ("admitted", "queries", "harm", "inputs")))
        if v["subset"] == "inventory":
            print(v["rule"], v["admitted"], v["n"], v["harm"], v["cells"])
    write_csv(dest/"simultaneous_inputs.csv", cells)
    write_csv(dest/"simultaneous_counts.csv", summary)


if __name__ == "__main__":
    main()
