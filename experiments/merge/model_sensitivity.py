"""Model effects with two actual all-old captures. See BASELINES.md."""
from collections import Counter
from statistics import median

from .build import RESULTS
from .graph_report import (COUNTS, N, ROOT, STUDIES, by, cluster, confirm, describe_cell,
                           extract, process, request_effect, request_key)
from .stats import data, write_csv

PRIMARY = dict(kv_history="new", attention_scope="new", sites="all", lm_scope="all",
               awq="all", air_model="new", lookup="new")
MARGINS = [(.005, "half"), (.01, "material"), (.02, "double")]
DIRECTIONS = {"slower": 1, "faster": -1}
LABELS = (*DIRECTIONS, "inside", "unresolved", "unstable", "invalid")


def label(lo, hi, eps=.01):
    assert 0 < lo <= hi and 0 < eps < 1
    if lo > 1+eps:
        return "slower"
    if hi < 1-eps:
        return "faster"
    if lo >= 1-eps and hi <= 1+eps:
        return "inside"
    return "unresolved"


def swap(r, arm):
    """The denominator changes inside each block of the *same* graph measurement."""
    assert len(r["order"]) == 11 and r["inner"] == 1
    assert arm not in {"old", "aa"}
    return request_effect({**r, "samples": {**r["samples"], "old": r["samples"]["aa"]}}, arm)


def envelope(groups):
    """Controls may be correlated. Require agreement under every denominator and fold."""
    low, high, small, large, least, most = [], [], [], [], [], []
    for values in groups:
        assert len(values) == N
        _, lo, hi = cluster(values)
        low.append(lo)
        high.append(hi)
        least.append(min(values))
        most.append(max(values))
        for i in range(N):
            _, a, b = cluster(values[:i] + values[i+1:])
            small.append(a)
            large.append(b)
    return dict(lower=min(low), upper=max(high), minus_lo=min(low+small), minus_hi=max(high+large),
                every_lo=min(least), every_hi=max(most))


def loads(study, files):
    requests, scores, traces, alt = [], [], [], {}
    for path in files:
        rows = data(path)
        # Reuse the numeric criteria, A/A validation and setup checks of the main study.
        extract(study, [r for r in rows if r.get("phase") == "full" or r["kind"] == "trace"],
                requests, scores, traces)
        for r in rows:
            if r["kind"] != "time" or r["phase"] != "full":
                continue
            assert "aa" in r["samples"]
            for arm in sorted(r["samples"]):
                if arm in ("aa", "old"):
                    continue
                key = request_key(study, r)+(arm,)
                assert key not in alt
                alt[key] = swap(r, arm)["ratio"]
    for req in requests:
        if req["arm"] != "aa":
            req["alt"] = alt.pop(request_key(study, req)+(req["arm"],))
    assert not alt
    return requests, traces


def details(study, rows, trace):
    """One record per full setting and intervention, with old and duplicate-old effects."""
    keys = STUDIES[study]
    pri = PRIMARY[study]
    first = "first1" if study in ("kv_history", "attention_scope") else "first"
    half = f'first{trace[0]["layers"]//2}' if first == "first1" else "half"
    table = list(confirm(list(process(rows, study)), study))
    aa, = [x for x in table if x["arm"] == "aa"]
    group = by(rows, ("arm", "run"))
    extra = {first: "first", "quarter": "quarter", half: "half", "last": "last", pri: "full"}
    seen = 0
    for t in table:
        name = t["arm"]
        if name == "aa":
            continue
        seen += name == pri
        info = dict(study=study, **describe_cell(study, t), arm=name,
                    scope=extra.get(name, "control"), primary=int(name == pri),
                    valid=t["valid"], screen_valid=t["valid_screen"],
                    valid_all=int(t["valid"] and t["valid_screen"] and aa["valid"]
                                  and aa["valid_screen"]), stable_aa=t["stable_aa"],
                    aa_valid=aa["valid"], aa_max=t["worst_aa"], aa_lo=aa["lower"], aa_hi=aa["upper"],
                    old_us=t["old_us"], delta=t["delta"], ratio=t["ratio"],
                    lo=t["lower"], hi=t["upper"])
        groups = [[x[k] for x in group[name, r]] for k in ("ratio", "alt") for r in (1, 2)]
        alt_intervals = [cluster(x) for x in groups[2:]]
        combine = envelope(groups)
        info.update(alt_ratio=median(v[0] for v in alt_intervals),
                    alt_lo=min(v[1] for v in alt_intervals), alt_hi=max(v[2] for v in alt_intervals),
                    alt1=alt_intervals[0][0], alt2=alt_intervals[1][0],
                    aa1=aa["ratio1"], aa2=aa["ratio2"],
                    ratio0=t["ratio0"], ratio1=t["ratio1"], ratio2=t["ratio2"],
                    **combine)
        assert min(t["lower"], info["alt_lo"]) == info["lower"]
        assert max(t["upper"], info["alt_hi"]) == info["upper"]
        assert 0 < info["every_lo"] <= info["minus_lo"] <= info["lower"]
        assert info["every_hi"] >= info["minus_hi"] >= info["upper"]
        status = ("invalid" if not t["valid"] or not aa["valid"] else
                  "unstable" if not t["stable_aa"] else "")
        for eps, tag in MARGINS:
            for arm, lo, hi in (("main", "lo", "hi"), ("alt", "alt_lo", "alt_hi"),
                                ("both", "lower", "upper")):
                info[arm+"_"+tag] = status or label(info[lo], info[hi], eps)
            assert t[tag] == (None if status else DIRECTIONS.get(info["main_"+tag], 0))
        info.update(without_one=status or label(info["minus_lo"], info["minus_hi"]),
                    every=status or label(info["every_lo"], info["every_hi"]))
        yield info
    assert seen == 1


def reversals(rows):
    """A switch from unresolved to a material effect is not a reversal."""
    target, = [v for v in rows if v["primary"]]
    for x in rows:
        if x["scope"] in ("control", "full"):
            continue
        info = dict(study=x["study"], **describe_cell(x["study"], x),
                    scope=x["scope"], arm=x["arm"], ratio=x["ratio"], target=target["ratio"],
                    valid_all=int(x["valid_all"] and target["valid_all"]))
        for mode in ("main_material", "both_material", "without_one", "every"):
            a, b = x[mode], target[mode]
            info[mode] = a
            info["full_"+mode] = b
            info["flip_"+mode] = int(DIRECTIONS.get(a, 0)*DIRECTIONS.get(b, 0) == -1)
        yield info


def counts(rows):
    for (study, pr), items in by([x for x in rows if x["primary"]], ("study", "pr")).items():
        for mode in [*[k+"_"+m for _, m in MARGINS for k in ("main", "alt", "both")],
                     "without_one", "every"]:
            c = Counter(x[mode] for x in items)
            assert c.keys() <= set(LABELS)
            yield dict(study=study, pr=pr, rule=mode, settings=len(items),
                       **{k:c[k] for k in LABELS},
                       calibration_fail=sum(not x["stable_aa"] for x in items),
                       invalid_screen=sum(not x["screen_valid"] for x in items),
                       any_invalid=sum(not x["valid_all"] for x in items),
                       clean_slower=sum(x[mode] == "slower" and x["valid_all"] for x in items),
                       clean_faster=sum(x[mode] == "faster" and x["valid_all"] for x in items))


def report(root=RESULTS, dest=ROOT):
    effects, flips = [], []
    for study, n in COUNTS.items():
        files = sorted(p for p in (root/study).glob("*.jsonl.gz") if not p.name.startswith("mixed-"))
        req, trace = loads(study, files)
        keys = STUDIES[study]
        tr = by(trace, keys)
        settings = by(req, keys)
        assert len(settings) == n
        for k, rows in settings.items():
            block = list(details(study, rows, tr[k]))
            effects.extend(block)
            flips.extend(reversals(block))
    assert sum(x["primary"] for x in effects) == sum(COUNTS.values()) == 281
    write_csv(dest/"model_baselines.csv", effects)
    write_csv(dest/"model_classification.csv", list(counts(effects)))
    write_csv(dest/"model_reversals.csv", flips)
    print("settings", sum(COUNTS.values()), "scope contrasts", len(flips),
          "material reversals", sum(x["flip_main_material"] for x in flips))


if __name__ == "__main__":
    report()
