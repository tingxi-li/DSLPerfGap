"""Compare weighted isolated latency changes to observed changes in a full forward."""
import argparse
from pathlib import Path
from statistics import median

from .report import RESULTS, ratio, read, save, stats
from .shape_assets import ARMS, CASES, METHODS, batches, method


def forecast(groups, arm, ref, prep):
    def predicted(row):
        return row[prep][method(arm, row)] - row[prep][method(ref, row)]
    # At single-site coverage only the first layer changes. No unmeasured
    # native operator time enters the difference.
    return sum(len(r["names"])*predicted(r) for r in groups if method(arm, r) != "stock")


def inspect(group, times):
    for g in group:
        for prep in ("evict", "repeat"):
            matching, = [r for r in times if r["index"] == g["index"] and r["prep"] == prep]
            assert len(matching["order"]) == 21 and set(matching["samples"]) == set(METHODS)
            assert g[prep] == {a: median(v) for a, v in matching["samples"].items()}
        win = g["exact"]["target"] and g["evict"]["source"] >= 1.10*g["evict"]["target"]
        assert g["winner"] == ("target" if win else "source")


def summarize(rows, test_ids, fields, predicted):
    choices, = [r for r in rows if r["kind"] == "decision"]
    groups = choices["groups"]
    assert len(groups) == 12 and sum(len(g["names"]) for g in groups) == 53
    assert len({n for g in groups for n in g["names"]}) == 53
    isolated = [r for r in rows if r["kind"] == "time" and r["phase"] == "shape"]
    measured = [r for r in rows if r["kind"] == "time" and r["phase"] == "full"]
    assert len(isolated) == 24 and all(r["s"] <= choices["s"] for r in isolated)
    assert [r["request"] for r in measured] == test_ids
    assert all(choices["s"] < r["s"] and len(r["order"]) == 9 for r in measured)
    inspect(groups, isolated)
    for g in groups:
        for name in METHODS:
            predicted.append(dict(**fields, first=g["index"], module=g["name"], freq=len(g["names"]),
                                  channels=g["shape"][1], height=g["shape"][2], span=g["elements"],
                                  method=name, winner=g["winner"], guard=g["dispatch"], exact=g["exact"][name],
                                  evict_us=g["evict"][name], repeat_us=g["repeat"][name]))
    values = stats(measured)
    assert set(values) == set(ARMS)
    for arm in ARMS:
        checks = [r for r in rows if r["kind"] == "check" and r["arm"] == arm]
        assert [r["request"] for r in checks] == test_ids
        ref = checks[0]["reference"]
        old = values[ref]
        new = values["one_new" if ref == "one" else "all_new"]
        y = values[arm]
        med, lo, hi = ratio(y, old)
        to_new, nl, nh = ratio(y, new)
        to_stock, sl, sh = ratio(y, values["stock"])
        aa, al, ah = ratio(values[ref+"_aa"], old) if ref != "stock" else (None,)*3
        ok = sum(c["passed"] for c in checks)
        stable = ref != "stock" and al >= .99 and ah <= 1.01
        local = all(g["exact"].get(method(arm, g), True) for g in groups)
        assert all(c["local_exact"] == local for c in checks)
        assert all(c["passed"] == (local and c["pair_exact"] and c["numeric"]) for c in checks)
        yield dict(**fields, arm=arm, reference=ref, us=median(y), ref_us=median(old),
                   observed_us=median(a-b for a, b in zip(y, old, strict=True)),
                   predict_us=forecast(groups, arm, ref, "evict") if ref != "stock" else None,
                   repeat_us=forecast(groups, arm, ref, "repeat") if ref != "stock" else None,
                   relative=med, lo=lo, hi=hi, vs_new=to_new, new_lo=nl, new_hi=nh,
                   vs_stock=to_stock, stock_lo=sl, stock_hi=sh, aa=aa, aa_lo=al, aa_hi=ah,
                   requests=len(measured), passed=ok, local_exact=local, numeric=sum(c["numeric"] for c in checks),
                   exact=sum(c["pair_exact"] for c in checks), same_class=sum(c["same_class"] for c in checks),
                   max_l2=max(c["rel_l2"] for c in checks), stable_aa=stable if ref != "stock" else None,
                   regression=stable and ok == len(measured) and lo > 1.01,
                   selection_s=choices["selection_s"],
                   target_sites=sum(len(g["names"]) for g in groups if method(arm, g) == "target"))


def tables(root):
    predicted, results = [], []
    for run in (0, 1):
        path = root / f"shapes{run}.jsonl.gz"
        if not path.exists():
            continue
        data = read(path)
        ids = batches(run)
        assert data[1]["ids"] == ids and not data[1]["smoke"]
        for px, b in CASES:
            fields = dict(run=run, pixels=px, batch=b, new_geometry=px == 256 or b == 4)
            rows = [r for r in data if r.get("pixels") == px and r["batch"] == b]
            results.extend(summarize(rows, [x[0] for x in ids[1:]], fields, predicted))
    if results:
        save(root / "shapes.csv", results)
        save(root / "per_shape.csv", predicted)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=RESULTS)
    tables(p.parse_args().out)
