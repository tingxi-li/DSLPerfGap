"""Reconstruct three complete public benchmark grids and compare the baselines."""
import argparse
from collections import defaultdict
from pathlib import Path
import statistics as st

from .build import HERE, RESULTS
from .design import read
from .stats import data, pair, write_csv


def checked_groups(records):
    """Match one exact-output check set to exactly two preparations.

    The same [1,N,K] input can be measured with ten implementations
    first and four on each of the two 2-D layouts.
    """
    checks={}
    identity=None
    seen=set()
    def workload(row):
        return tuple(row.get(k) for k in
                     ("run","pr","phase","m","n","k","index","shape","dim","dtype","pattern"))
    for row in records:
        kind=row["kind"]
        if kind=="check":
            if not checks:
                identity=workload(row)
            assert workload(row)==identity and not seen and row["arm"] not in checks
            checks[row["arm"]]=row["passed"]
        elif kind=="time":
            mode=row["prep"]
            assert workload(row)==identity and mode in ("evict","repeat") and mode not in seen
            samples=row["samples"]
            assert set(samples)==set(checks) and all(checks.values())==row["valid"]
            assert len(row["order"])==31 and all(sorted(v)==sorted(samples) for v in row["order"])
            assert all(len(v)==31 and min(v)>0 for v in samples.values())
            seen.add(mode)
            yield row,checks
            if len(seen)==2:
                checks={}
                seen=set()
                identity=None
        else:
            assert not checks
            if kind=="estimator":
                assert sorted(row["order"])==sorted(row["values"])==sorted(row["checks"])
                assert len(row["order"])==3 and row["valid"]==all(row["checks"].values())
            yield row,None
    assert not checks and not seen


def table(src, f):
    design = {(int(x["pr"]), x["dtype"], int(x["index"])): x
              for x in read(HERE/"public_reductions.csv")}
    grid, tiles, summary, details = [], [], [], []
    for name in ("952", "12858", "12859", "tile"):
        for i in range(3):
            records = data(src/f"{name}-{i}.jsonl.gz")
            assert records[1]["run"] == i and not records[1]["smoke"]
            for x,checks in checked_groups(records):
                kind = x["kind"]
                if kind == "grid":
                    ctas = x["ctas"]
                    meta = x["meta"]
                if kind not in ("time", "estimator"):
                    continue
                series = dict(pr=x["pr"], run=x["run"])
                if name != "tile":
                    a = design[x["pr"], x["dtype"], x["index"]]
                    series.update(index=x["index"], shape=x["shape"], dtype=x["dtype"],
                                  pattern=x["pattern"], published=float(a["published_vs_torch"]))
                    assert x["shape"] == a["shape"]
                else:
                    series.update(m=x["m"], n=x["n"], k=x["k"], **meta)
                if kind == "estimator":
                    values = {k: v for k, v in x["values"].items()}
                    assert all(y > 0 for y in values.values())
                    grid.append(dict(**series, phase="grid", prep="do_bench", **values,
                                     new_old=values["new"]/values["old"],
                                     new_torch=values["new"]/values["torch"], valid=int(x["valid"])))
                else:
                    samples = x["samples"]
                    for arm, v in samples.items():
                        if arm == "old":
                            continue
                        cmp = pair(samples["old"], v)
                        info = dict(**series, phase=x["phase"], prep=x["prep"], arm=arm,
                                    valid=int(checks["old"] and checks[arm]), **cmp)
                        if name == "tile":
                            info.update(ctas=ctas.get(arm) if x["phase"]=="noninner" else None,
                                        old_ctas=ctas["old"] if x["phase"]=="noninner" else None,
                                        vs_new=pair(samples["new"], v)["ratio"])
                            tiles.append(info)
                        else:
                            details.append(info)
                    if name != "tile":
                        vals = {k: st.median(v) for k, v in samples.items()}
                        cmp = pair(samples["old"], samples["new"])
                        cmp_t = pair(samples["torch"], samples["new"])
                        grid.append(dict(**series, phase=x["phase"], prep=x["prep"], **vals,
                                         new_old=cmp["ratio"], new_torch=cmp_t["ratio"],
                                         lo_old=cmp["lo"], lo_torch=cmp_t["lo"],
                                         valid=int(x["valid"]), aa_ratio=pair(samples["old"], samples["aa"])["ratio"]))
        if name != "tile":
            pr = int(name)
            for dtype in ["all", "float16", "float32", "bfloat16", "bool"]:
                mask = lambda x: x["pr"] == pr and (x["dtype"]==dtype or dtype=="all")
                expected = [x for x in design.values() if int(x["pr"]) == pr and
                            (dtype=="all" or x["dtype"] == dtype)]
                if not expected:
                    continue
                for prep in ("publication", "do_bench", "evict", "repeat"):
                    for trial in ([None] if prep=="publication" else [0, 1, 2]):
                        chosen = [x for x in grid if mask(x) and x["pattern"] == "normal"
                                  and x["prep"]==prep and x["run"] == trial]
                        if prep!="publication":
                            assert len(chosen) == len(expected)
                        for ref in (["torch"] if prep=="publication" else ["torch", "old"]):
                            vals = ([float(x["published_vs_torch"]) for x in expected] if prep=="publication"
                                    else [1/x["new_"+ref] for x in chosen if x["valid"]])
                            if not vals:
                                continue
                            gain = st.geometric_mean(vals)
                            complete = len(vals)==len(expected)
                            summary.append(dict(pr=pr, dtype=dtype, prep=prep, run=trial, vs=ref,
                                                total=len(expected), valid=len(vals), complete=int(complete),
                                                geo=gain, arithmetic=st.mean(vals), low=min(vals), high=max(vals),
                                                losses=sum(v<1 for v in vals), alerts=sum(v<1/1.2 for v in vals),
                                                admit_geo=int(complete and gain>=1.1),
                                                joint_gate=int(complete and gain>=1.1 and min(vals)>=1/1.2)))
    assert len(grid) == (170*3 + 2*6*6*2)*3
    assert len(tiles) == (52*9+14*2*3)*2*3
    group = defaultdict(list)
    for row in grid:
        group[tuple(row[k] for k in ("pr", "dtype", "index", "pattern", "prep"))].append(row)
    compare = []
    for _, rows in group.items():
        assert [x["run"] for x in rows] == [0,1,2]
        a,b,c = rows
        ok = all(x["valid"] for x in rows)
        base = {k:a[k] for k in ("pr","dtype","index","shape","pattern","prep")}
        if a["pattern"]=="normal":
            base["published"] = a["published"]
        for ref in ("old","torch"):
            y = dict(**base, vs=ref, valid=int(ok))
            if ok:
                ratios = [r["new_"+ref] for r in rows]
                y.update(ratio0=ratios[0], ratio1=ratios[1], ratio2=ratios[2],
                         gain=1/st.median(ratios), ref_us=st.median(r[ref] for r in rows),
                         new_us=st.median(r["new"] for r in rows), alarm=int(ratios[0]>1.2))
                if a["prep"]!="do_bench":
                    lo = min(b["lo_"+ref], c["lo_"+ref])
                    y.update(lower=lo, confirmed=int(lo>1.2),
                             aa_gap=max(abs(x["aa_ratio"]-1) for x in rows))
            compare.append(y)
    f.mkdir(exist_ok=True, parents=True)
    for filename, rows in (("reduction_public",grid),("reduction_tile",tiles),("reduction_controls",details),
                            ("reduction_summary",summary),("reduction_comparators",compare)):
        write_csv(f/(filename+".csv"), rows)
    for row in summary:
        if row["dtype"]=="all" and row["run"] in (None,0):
            print(row["pr"],row["prep"],row["vs"],row["valid"],round(row["geo"],3),
                  row["losses"],row["alerts"],row["joint_gate"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--src", type=Path, default=RESULTS/"reductions")
    p.add_argument("--dest", type=Path, default=RESULTS/"tables")
    a = p.parse_args()
    table(a.src,a.dest)
