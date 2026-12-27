"""Paired GroupNorm contrasts at a fixed input and separate across-H descriptions."""
from statistics import median
import numpy as np

from .build import RESULTS
from .graph_report import ROOT, by
from .stats import data, pair, interval, write_csv

DIMS = ("boundary", "per_group", "length", "width", "shift")
DATA = ("old","aa","new","old_small","new_small","old_large","new_large","size",
        "channels","both","divisor")
EXTRA = (("old_small","old_large"), ("new_small","new_large"),
         ("new","new_small"), ("new","new_large"), ("new","both"), ("new","size"),
         ("new","channels"), ("new","divisor"), ("divisor","both"), ("size","both"))


def observed(records):
    assert not records[1]["smoke"]
    rows = [r for r in records if "boundary" in r]
    cells = by(rows, DIMS)
    assert len(cells) == 60
    for attrs, members in cells.items():
        cfg = dict(zip(DIMS, attrs))
        checks = {r["arm"]:r for r in members if r["kind"]=="check"}
        assert set(checks) == set(DATA)
        base = cfg["boundary"]
        target = base*(1+(cfg["shift"]==1))
        for arm, check in checks.items():
            md = check["launch"]
            width = base if arm.endswith("_small") else 2*base if arm.endswith("_large") else target
            assert md["block"] == width and md["warps"] == 4
            assert len(check["pair"]) == len(check["reference"]) == 3
        for name in ("old","new"):
            actual = name+("_small" if target == base else "_large")
            assert checks[name]["launch"] == checks[actual]["launch"]
        assert checks["aa"]["launch"] == checks["old"]["launch"]
        times = [r for r in members if r["kind"]=="time"]
        assert sorted(t["prep"] for t in times) == ["evict","repeat"]
        for t in times:
            z = t["samples"]
            assert set(z) == set(DATA) and len(t["order"])==31
            assert all(len(v)==31 for v in z.values()) and all(sorted(o)==sorted(DATA) for o in t["order"])
            detail = dict(**cfg, run=t["run"], prep=t["prep"])
            for a,b in [("old",k) for k in DATA[1:]] + list(EXTRA):
                ok = all(checks[k]["passed"] for k in (a,b))
                yield dict(**detail, baseline=a, arm=b, valid=int(ok), **pair(z[a],z[b]),
                           **checks[b]["launch"])
            # Full 2x2 on multiplicative time. An interaction of one denotes
            # independent multiplicative effects. All four observations share a block.
            num = np.multiply(z["both"], z["new"])
            den = np.multiply(z["channels"], z["size"])
            ok = all(checks[k]["passed"] for k in ("new","both","size","channels"))
            r, l, h = interval(num/den)
            yield dict(**detail, baseline="channels*size", arm="both*new", valid=int(ok),
                       ratio=r,lo=l,hi=h)


def reduce_processes(runs, keys=(*DIMS,"prep","baseline","arm")):
    for key, members in by(runs, keys).items():
        a,b,c = sorted(members, key=lambda r:r["run"])
        assert (a["run"],b["run"],c["run"]) == (0,1,2)
        value = dict(zip(keys,key))
        value.update(valid=min(r["valid"] for r in members), confirmed_valid=min(b["valid"],c["valid"]),
                     ratio0=a["ratio"],ratio1=b["ratio"],ratio2=c["ratio"],
                     ratio=median(r["ratio"] for r in members), lower=min(b["lo"],c["lo"]),
                     upper=max(b["hi"],c["hi"]))
        value.update(harmed=int(value["confirmed_valid"] and value["lower"]>1.2),
                     gain=int(value["confirmed_valid"] and value["upper"]<1/1.1))
        if "old_us" in a:
            for k in ("old_us","new_us","delta"):
                value[k] = median(r[k] for r in members)
            if "cubin" in a:
                value["same_code"] = int(a["cubin"]==b["cubin"]==c["cubin"])
                value.update({k:a[k] for k in list(a)[list(a).index("cubin"):]})
                for k in ("block","warps","registers","spills","div","ptx_size"):
                    if k in a:
                        value[k] = a[k]
        yield value


def edges(summary):
    base = ("boundary","per_group","prep")
    for key, members in by(summary, base).items():
        vals = {(r["shift"],r["baseline"],r["arm"]):r for r in members}
        for d in (-1,1):
            row = dict(zip(base,key),shift=d)
            center = vals[0,"old","new"]
            other = vals[d,"old","new"]
            row.update(center=center["ratio"],other=other["ratio"],
                       valid=min(center["valid"], other["valid"]),
                       center_gain=center["gain"],other_gain=other["gain"],
                       center_loss=center["harmed"],other_loss=other["harmed"],
                       flip=int((center["gain"] and other["harmed"]) or
                                (center["harmed"] and other["gain"])))
            for k in ("old","new","new_small","new_large","size","both"):
                a = k if k!="old" else "new"
                field = "old_us" if k=="old" else "new_us"
                ctr, off = vals[0,"old",a], vals[d,"old",a]
                row[k+"_valid"] = min(ctr["valid"],off["valid"])
                row[k+"_jump"] = off[field]/ctr[field]
            for a,b,name in (("new_small","new_large","tile"),("new","new_small","restore"),
                             ("new","both","specialize"),("channels*size","both*new","interaction")):
                r = vals[d,a,b]
                row.update({name+"_"+q:r[q] for q in ("ratio","valid","lower","upper")})
            yield row


if __name__ == "__main__":
    runs = [r for i in range(3) for r in observed(data(RESULTS/"group"/f"group-{i}.jsonl.gz"))]
    summary = list(reduce_processes(runs))
    edge = list(edges(summary))
    write_csv(ROOT/"group_factorial_runs.csv", runs)
    write_csv(ROOT/"group_factorial.csv",summary)
    write_csv(ROOT/"group_edges.csv",edge)
    assert len(edge)==80
    for prep in ("evict","repeat"):
        v = [r for r in summary if r["prep"]==prep and r["baseline"]=="old" and r["arm"]=="new"]
        print("GroupNorm",prep,len(v),"cells",sum(x["harmed"] for x in v),"losses",
              sum(x["gain"] for x in v),"gains",sum(x["flip"] for x in edge if x["prep"]==prep),"flips")
