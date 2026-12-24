"""Directly paired storage and dispatch interventions in paged attention."""
import argparse
from pathlib import Path
from statistics import median

import numpy as np

from .report import RESULTS, ratio, read, save, stats


def contrasts(values, arm):
    y = values[arm]
    row = dict(arm=arm, us=median(y))
    for base in ("old", "new", "both", "key", "value", "hybrid", "sdpa"):
        if base in values:
            center, lo, hi = ratio(y, values[base])
            row.update({f"vs_{base}": center, f"{base}_lo": lo, f"{base}_hi": hi})
    return row


def mixed(run, raw):
    for t in raw:
        if t["kind"] != "time" or t["phase"] != "cross":
            continue
        fields = ["totals", "heads", "lengths"]
        checks = [r for r in raw if r["kind"] == "check" and r["phase"] == "cross"
                  and all(t[k] == r[k] for k in fields)]
        assert set(t["samples"]) == {c["arm"] for c in checks}
        for c in checks:
            yield dict(run=run, totals="/".join(map(str, t["totals"])), heads=t["heads"],
                       queries="/".join(map(str, t["lengths"])), **contrasts(t["samples"], c["arm"]),
                       parent=c["parent"], pair_exact=c["pair_exact"], finite=c["finite"],
                       rel_l2=c["rel_l2"], max_abs=c["max_abs"])


def caller(run, raw):
    ids = raw[1]["docs"]
    for n in (512, 2048):
        for q in (1, 2, 128):
            passing = {}
            for phase in ("op", "full"):
                group = [r for r in raw if r.get("length") == n and r.get("chunk") == q
                         and r.get("phase") == phase]
                timed = [r for r in group if r["kind"] == "time"]
                assert [r["request"] for r in timed] == ids
                values = stats(timed)
                aa = ratio(values["aa"], values["old"]) if phase == "full" else (None,)*3
                for arm in values:
                    checks = [r for r in group if r["kind"] == "check" and r["arm"] == arm]
                    assert [r["request"] for r in checks] == ids
                    limit = .002 if phase == "op" else .005
                    result = dict(run=run, length=n, chunk=q, phase=phase, **contrasts(values, arm),
                                  parent=checks[0]["parent"], requests=len(timed),
                                  same_kernel=sum(r["pair_exact"] for r in checks),
                                  passed=sum(r["finite"] and r["rel_l2"] <= limit for r in checks),
                                  strict=sum(r["strict"] for r in checks), exact=sum(r["exact"] for r in checks),
                                  max_l2=max(r["rel_l2"] for r in checks),
                                  max_abs=max(r["max_abs"] for r in checks))
                    if phase == "op":
                        passing[arm] = result["passed"] == len(timed)
                    else:
                        stable = aa[1] >= .99 and aa[2] <= 1.01
                        local = passing["old" if arm == "aa" else arm] if arm != "sdpa" else None
                        good = local is not False and result["passed"] == len(timed)
                        result.update(top1=sum(r["top1"] for r in checks),
                                      aa=aa[0], aa_lo=aa[1], aa_hi=aa[2], stable_aa=stable,
                                      op_pass=local, regression=bool(stable and good and result["old_lo"] > 1.01))
                    yield result


def interaction(samples):
    """Post hoc factorial contrasts, holding the physical K buffer fixed."""
    old_with_old_v, old_with_new_v, new_with_old_v, new_with_new_v = (
        np.asarray(samples[k]) for k in ("key", "both", "hybrid", "new"))
    old_cost = old_with_new_v - old_with_old_v
    new_cost = new_with_new_v - new_with_old_v
    units = np.ones_like(old_cost)
    result = dict(pairs=len(units))
    for key, difference in (("v_old", old_cost), ("v_new", new_cost), ("interaction", new_cost-old_cost),
                            ("code_old_v", new_with_old_v-old_with_old_v), ("code_new_v", new_with_new_v-old_with_new_v)):
        # Bootstrap the signed, within-pair difference. The denominator is
        # one microsecond, so all statistics are on the same linear scale.
        center, lo, hi = ratio(difference, units)
        result.update({key+"_us": center, key+"_lo": lo, key+"_hi": hi})
    return result


def factorial(run, raw):
    times = [r for r in raw if r["kind"] == "time"]
    for t in times:
        if t["phase"] == "cross":
            yield dict(run=run, phase="cross", heads=t["heads"], totals="/".join(map(str, t["totals"])),
                       queries="/".join(map(str, t["lengths"])), **interaction(t["samples"]))
    for n in (512, 2048):
        for q in (1, 2, 128):
            for phase in ("op", "full"):
                rows = [r for r in times if r["phase"] == phase and r["length"] == n and r["chunk"] == q]
                assert [r["request"] for r in rows] == raw[1]["docs"]
                yield dict(run=run, phase=phase, heads=32, totals=n, queries=q, **interaction(stats(rows)))


def tables(root):
    micro, network, crossed = [], [], []
    for i in range(2):
        file = root / f"kv{i}.jsonl.gz"
        if file.exists():
            rows = read(file)
            assert not rows[1]["smoke"]
            micro.extend(mixed(i, rows))
            network.extend(caller(i, rows))
            crossed.extend(factorial(i, rows))
    if micro:
        save(root / "kv_layout.csv", micro)
        save(root / "kv_model.csv", network)
        save(root / "kv_interactions.csv", crossed)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=RESULTS)
    tables(p.parse_args().out)
