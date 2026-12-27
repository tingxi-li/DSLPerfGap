"""Matched changes to a merged implementation. See INTERVENTIONS.md for scope."""
from collections import Counter, defaultdict
import csv
import json
from math import isclose, isfinite
from statistics import median

from .build import RESULTS
from .stats import data, interval, lower_rank, write_csv

# raw subfolder, process name, timed mode, interventions on the new side
TRIALS = {
    28713: ("topk", "launcher", "direct", ("restore", "sort")),
    4012: ("granule", "group", "cold", ("dense", "zero_dense")),
    4989: ("granule", "group", "cold", ("w1", "w4")),
    11053: ("rollback", "tile", "graph", ("fix", "from_input", "from_output")),
    46170: ("joint", "joint", "evict", ("b32", "b64", "b128", "b256", "b512")),
    122970: ("soft", "122970", "evict", ("small", "generic", "small_generic")),
    144679: ("soft", "144679", "evict", ("warp1024", "no_reg", "both")),
}
DIRECT = 28713
LATER = frozenset("IJKLM")
ORDINARY = int(interval(range(1, 32))[1])
assert ORDINARY == 11 and sum(len(v[3]) for v in TRIALS.values()) == 20
GAIN = 1/1.10
LOSS = 1.20


def read(name):
    with (RESULTS / "tables" / (name + ".csv")).open(encoding="utf-8") as f:
        yield from csv.DictReader(f)


def encode(x):
    return json.dumps(x, sort_keys=True, separators=(",", ":"))


def specs():
    """Canonical identities for matching. Keep the first index for repeated settings."""
    for row in read("topk_bridge"):
        if int(row["control"]):
            continue  # different prefix distributions and a separate intervention
        p = dict(dist="default", stride=1, y=1, z=1, **{a:int(row[a]) for a in ("n", "m", "k")})
        yield 28713, int(row["index"]), p
    for name, kind, phase in (("granule_cases", "mode", "cold"), ("rollback_cases", "phase", "graph")):
        for row in read(name):
            if row[kind] != phase:
                continue
            pr = int(row.get("pr", 11053))
            parse = lambda k: json.loads(row[k])
            p = dict(dist=row["dist"], dtype=row["dtype"], offset=int(row["offset"]), shape=parse("shape"))
            if pr == 11053:
                p["scale"] = parse("extra")
            elif pr == 4012:
                p["axis"], p["depth"], p["off"] = parse("opt")
            else:
                assert pr == 4989
                p["axis"], p["bytes"] = parse("opt")
                p["extra"] = parse("extra")
            yield pr, int(row["index"]), p
    for family in ("joint", "soft"):
        for row in read(family + "_cells"):
            if row["phase"] != "evict" or row["before"] != "old" or row["after"] != "new":
                continue
            pr = int(row.get("pr", 46170))
            p = dict(m=int(row["m"]), n=int(row["n"]), dtype=row["dtype"],
                     groups=int(row.get("groups", 0)), spatial=int(row.get("spatial", 1)),
                     values="standard", xoff=int(row.get("xoff", 0)), boff=0, woff=0)
            yield pr, int(row["index"]), p


def main_inputs():
    by_shape = {}
    for row in read("workload_index"):
        pr = int(row["pr"])
        if row["frame"] not in LATER or row["selected"] != "1" or pr not in TRIALS:
            continue
        assert row["admitted"] == row["eligible"] == "1"
        assert row["phase"] == ("direct" if pr == DIRECT else "graph")
        k = (pr, encode(json.loads(row["parameters"])))
        assert k not in by_shape
        by_shape[k] = row
    assert Counter(p for p, _ in by_shape) == Counter({p:17 for p in TRIALS})
    return by_shape


def origin(t):
    if t is None:
        return "extra"
    if t["dev"] == "1":
        return "development"
    assert t["in_denominator"] == "1"
    if t["confirmed"] == "1":
        return "loss"
    if max(float(t["hi" + r]) for r in "12") < GAIN:
        return "gain"
    return "other"


def catalog():
    original = main_inputs()
    seen = {}
    rows = []
    for pr, j, p in sorted(specs(), key=lambda t: t[:2]):
        signature = encode(p)
        old = original.get((pr, signature))
        source = origin(old)
        first = seen.setdefault((pr, signature), j)
        panel = "held" if source in ("gain", "loss", "other") else source
        rows.append(dict(pr=pr, index=j, parameters=signature, panel=panel, unique=int(j == first),
                         first=first, original=old["index"] if old is not None else "", source=source))
    assert len({(t["pr"], t["index"]) for t in rows}) == len(rows)
    return rows


def reference():
    """Link to each original trial validator. Check every unmodified point estimate."""
    reports = {
        "topk": ("", "arm", "phase", 28713),
        "granule": ("base", "arm", "mode", None),
        "rollback": ("left", "right", "phase", 11053),
        "joint": ("before", "after", "phase", 46170),
        "soft": ("before", "after", "phase", None),
    }
    for name, (left, right, key, default) in reports.items():
        for t in read(name + "_runs"):
            pr = int(t["pr"]) if not default else default
            if (left and t[left] != "old") or t[right] != "new" or t[key] != TRIALS[pr][2]:
                continue
            # Granule validates every arm exactly before writing its run table.
            assert name == "granule" or t["valid"] == "1"
            yield (pr, int(t["index"]), int(t["run"])), t

def raw_inputs(rows):
    existing = dict(reference())
    requested = {(q["pr"], q["index"]) for q in rows}
    batches = defaultdict(dict)
    for pr, (folder, job, phase, controls) in TRIALS.items():
        for r in range(3):
            log = RESULTS / folder / f"{job}-{r}.jsonl.gz"
            for e in data(log):
                if e["kind"] != "time" or e["phase"] != phase or e.get("pr", pr) != pr:
                    continue
                j = e["index"]
                if (pr, j) not in requested:
                    assert pr == DIRECT and j >= 294
                    continue
                assert e["run"] == r and e["prep"] == "evict" and e["inner"] == e.get("calls", 1) == 1
                s = e["samples"]
                assert all(len(v) == 31 and all(isfinite(x) and x > 0 for x in v) for v in s.values())
                assert len(e["order"]) == 31 and all(sorted(v) == sorted(s) for v in e["order"])
                assert all(k in s or (pr, k) == (28713, "sort") for k in controls)
                # Check units, block pairing and the bootstrap indices.
                ref = existing.pop((pr, j, r))
                ratios = sorted(b/a for a,b in zip(s["old"], s["new"], strict=True))
                for v, key in ((median(s["old"]), "old_us"), (median(s["new"]), "new_us"),
                               (ratios[15], "ratio"), (ratios[10], "lo"), (ratios[-11], "hi")):
                    assert isclose(float(ref[key]), v, rel_tol=1e-10, abs_tol=1e-10), (pr, j, r, v, key, ref[key])
                group = batches[pr, j]
                assert r not in group
                group[r] = s
    assert set(batches) == requested
    assert all(pr == DIRECT and j >= 294 for pr, j, _ in existing)
    for (pr, _), g in batches.items():
        assert sorted(g) == [0, 1, 2] and set(g[0]) == set(g[1]) == set(g[2])
    return batches


def paired(a, b):
    z = list(zip(a, b, strict=True))
    return sorted(y/x for x,y in z), sorted(y-x for x,y in z)


def stable(s):
    x, d = paired(s["old"], s["aa"])
    return 1/1.05 <= median(x) <= 1.05 or abs(median(d)) < 2


def collect(rows):
    """Five time contrasts per (input,variant) using two controls."""
    arms = raw_inputs(rows)
    for desc in rows:
        pr = desc["pr"]
        g = arms[pr, desc["index"]]
        aa = all(stable(g[j]) for j in (1, 2))
        for name in TRIALS[pr][3]:
            if name not in g[0]:
                continue
            parts = {}
            for label, arm, refs in (("new", "new", ("old", "aa")),
                                     ("control", name, ("old", "aa")), ("step", name, ("new",))):
                parts[label] = [paired(g[j][key], g[j][arm]) for key in refs for j in (1, 2)]
            yield dict(**desc, arm=name, stable=int(aa)), parts


def bounds(parts, k):
    assert all(len(x) == len(y) == 31 for x, y in parts)
    q = dict(lo=min(x[k-1] for x,_ in parts), hi=max(x[-k] for x,_ in parts),
             dlo=min(y[k-1] for _,y in parts), dhi=max(y[-k] for _,y in parts))
    return dict(ratio=median(median(x) for x,_ in parts[:2]),
                delta=median(median(y) for _,y in parts[:2]), **q)


def classify(base, alt, step, valid=True):
    def result(x):
        if not valid:
            return "unstable"
        if x["lo"] > LOSS:
            return "loss"
        if x["hi"] < GAIN:
            return "gain"
        if x["hi"] <= LOSS and x["lo"] > GAIN:
            return "between"
        return "open"
    status, option = result(base), result(alt)
    cleared = status == "loss" and alt["hi"] <= LOSS
    recovered = cleared and step["hi"] < GAIN
    lost_gain = status == "gain" and alt["lo"] > GAIN and step["lo"] > 1.10
    created = valid and base["hi"] <= LOSS and option == "loss" and step["lo"] > 1.10
    return dict(merged=status, alternative=option, loss=int(status == "loss"), gain=int(status == "gain"),
                safe=int(valid and base["hi"] <= LOSS), cleared=int(cleared),
                recovered=int(recovered), saved2=int(recovered and step["dhi"] < -2),
                retained=int(status == option == "gain"), forfeited=int(lost_gain),
                created=int(created), created2=int(created and step["dlo"] > 2),
                still=int(status == option == "loss"))


def estimates(data):
    tails = len(data) * 5 * 2 * 2 * 2
    rank = lower_rank(31, tails)
    assert 1 <= rank < ORDINARY
    for tag, parts in data:
        for method, k in (("ordinary", ORDINARY), ("joint", rank)):
            limits = {key: bounds(z, k) for key,z in parts.items()}
            fields = {f"{key}_{m}":v for key,y in limits.items() for m,v in y.items()}
            yield dict(**tag, method=method, rank=k, tails=tails if method == "joint" else 2,
                       **classify(*[limits[key] for key in ("new", "control", "step")], valid=tag["stable"]),
                       **fields)


def held():
    changes = {q["url"]:q for q in read("change_index") if q["confirmed"] == "1"}
    assert len(changes) == 18 and len({t["pr"] for t in changes.values()}) == 18
    for t in read("workload_index"):
        if t["in_denominator"] == "1" and t["url"] in changes:
            assert t["frame"] == changes[t["url"]]["frame"]
            yield t


def assign(entries, weights):
    """Full universal claim versus a claim conditional on matched cases only."""
    ans = {}
    for start, end, plural in (("loss", "recovered", "losses"), ("gain", "retained", "gains")):
        primary = [q for q in entries if q["source"] == start]
        n = len(primary)
        assert n <= weights[start]
        same = sum(q[start] for q in primary)
        count = sum(q[end] for q in primary)
        assert count <= same <= n
        ans.update({"original_"+plural:weights[start], "matched_"+plural:n,
                    "replicated_"+plural:same, "original_"+end:count,
                    "all_matched_"+end:int(n > 0 and n == count),
                    "all_"+end:int(n > 0 and weights[start] == count)})
    ans["original_forfeited"] = sum(t["forfeited"] for t in entries if t["source"] == "gain")
    return ans


def inventory(entries):
    originals = defaultdict(Counter)
    for row in held():
        originals[int(row["pr"])][origin(row)] += 1
    groups = defaultdict(list)
    for t in entries:
        if t["panel"] != "development" and t["unique"]:
            groups[t["method"], t["pr"], t["arm"], t["panel"]].append(t)
    for (method, pr, arm, panel), g in sorted(groups.items()):
        assert len(g) == len({q["parameters"] for q in g})
        counts = {key:sum(q[key] for q in g) for key in (
            "stable","loss","gain","safe","cleared","recovered","saved2","retained","forfeited","created",
            "created2","still")}
        primary = assign(g, originals[pr]) if panel == "held" else {}
        assert counts["forfeited"] + counts["retained"] <= counts["gain"]
        yield dict(method=method, pr=pr, arm=arm, panel=panel, inputs=len(g), **counts,
                   gain_undecided=counts["gain"]-counts["forfeited"]-counts["retained"], **primary)


def coverage(entries):
    by_case = defaultdict(list)
    for t in entries:
        if t["panel"] == "held" and t["unique"]:
            by_case[t["method"], t["pr"], int(t["original"])].append(t)
    records = [t for t in held() if t["frame"] in LATER]
    assert len(records) == 160 and len({t["url"] for t in records}) == 10
    assert sum(t["confirmed"] == "1" for t in records) == 22
    for method in ("ordinary", "joint"):
        for t in records:
            pr, i, original = int(t["pr"]), int(t["index"]), origin(t)
            options = by_case.pop((method, pr, i), [])
            assert len({q["merged"] for q in options}) <= 1
            assert all(q["parameters"] == encode(json.loads(t["parameters"])) and q["source"] == original
                       for q in options)
            q = options[0] if options else {}
            evidence = {v:"|".join(s["arm"] for s in options if s[v]) for v in (
                "cleared", "recovered", "saved2", "retained", "forfeited", "created")}
            reason = "no_trial" if pr not in TRIALS else "unmatched" if not options else ""
            yield dict(method=method, pr=pr, url=t["url"], original=i, parameters=t["parameters"], source=original,
                       reason=reason, arms=len(options), index=q.get("index",""), merged=q.get("merged",""),
                       replicated=int(q.get("merged") == original) if original in ("loss", "gain") and q else "",
                       **evidence)
    assert not by_case


def crosswalk(status, summary):
    all_models = list(read("model_settings"))
    newgrid = [q for q in read("later_grid_replication") if q["method"]=="ordinary" and q["primary"]=="1"]
    assert len(newgrid) == 22
    for t in read("change_index"):
        if t["confirmed"] != "1":
            continue
        pr = int(t["pr"])
        models = [q for q in all_models if q["url"] == t["url"]]
        usable = [q for q in models if q["status"]=="eligible"]
        grid = [q for q in newgrid if int(q["pr"]) == pr]
        fields = {k:t[k] for k in ("frame","pr","url","repository","op","source_level","review_basis",
                                     "speed0","held","losses","joint","git_restored","public_admitted")}
        rows = [r for r in status if r["pr"] == pr and r["source"] == "loss"]
        if t["frame"] in LATER:
            assert len(grid) == int(t["losses"]) and all(q["pair"]=="1" for q in grid)
            fields.update(one_change=sum(int(q["one_gain"]) for q in grid),
                          matched=sum(bool(q["arms"]) for q in rows if q["method"]=="ordinary"))
            if pr in TRIALS:
                for method in ("ordinary", "joint"):
                    cases = [q for q in rows if q["method"] == method]
                    arms = [q for q in summary if q["method"] == method and q["pr"] == pr and q["panel"] == "held"]
                    fields[method+"_replicated"] = sum(q["replicated"]==1 for q in cases)
                    fields[method+"_union"] = sum(bool(q["recovered"]) for q in cases)
                    fields[method+"_saved2"] = sum(bool(q["saved2"]) for q in cases)
                    fields[method+"_single"] = "|".join(q["arm"] for q in arms if q["all_recovered"])
                    fields[method+"_complete"] = "|".join(q["arm"] for q in arms if q["all_recovered"] and q["all_retained"])
                    fields[method+"_tested"] = len(arms)
            else:
                fields["ordinary_tested"] = fields["joint_tested"] = 0
        panels = sorted({q["panel"] for q in models})
        assert len(panels) <= 1
        yield dict(**fields, model_panel="|".join(panels), models_tested=len(models), models_eligible=len(usable),
                   **{"model_"+a:sum(q["primary"]==a for q in usable) if usable else ""
                      for a in ("slower","faster","inside","unresolved")})


def main():
    catalog_rows = catalog()
    trials = list(collect(catalog_rows))
    effects = list(estimates(trials))
    summary = list(inventory(effects))
    status = list(coverage(effects))
    ledger = list(crosswalk(status, summary))
    assert len(ledger) == 18 and len(summary) == 80
    for name, items in (("catalog",catalog_rows), ("effects",effects), ("summary",summary),
                        ("coverage",status), ("ledger",ledger)):
        write_csv(RESULTS / "tables" / f"intervention_{name}.csv", items)
    print("Recorded controls", len(trials), "unique grid", sum(q["unique"] for q in catalog_rows))
    for method in ("ordinary", "joint"):
        lost = [t for t in status if t["method"]==method and t["source"]=="loss"]
        print(method, len(lost), "matched", sum(bool(t["arms"]) for t in lost),
              "replicated", sum(t["replicated"]==1 for t in lost), "recovered", sum(bool(t["recovered"]) for t in lost))


if __name__ == "__main__":
    main()
