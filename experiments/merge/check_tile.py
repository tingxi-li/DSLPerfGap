"""Audit all three panels of the Tile figure using the standard library only.

This reader works from the original logs. Published CSV numbers are only
read after recovery of the three results. Use Python without -O.
"""
from collections import Counter, defaultdict
from math import comb, isclose, isfinite
from pathlib import Path
from statistics import median, geometric_mean
import csv
import gzip
import json

ROOT = Path(__file__).resolve().parent/"results"
WIDTHS = (1023,1024,1025)
GRIDS = (4,1,5)
ARMS = ("new","fix")
RUNS = range(3)
SITES = {3:1,10:1,159:1,167:4,171:6}


def source(name,run):
    with gzip.open(ROOT/f"{name}-{run}.jsonl.gz") as f:
        lines = [json.loads(t) for t in f]
    assert [r["kind"] for r in (lines[0],lines[-2],lines[-1])]==["env","complete","done"]
    assert not lines[1]["smoke"]
    return lines[2:-2]


def table(name):
    with (ROOT/"tables"/(name+".csv")).open(encoding="utf8") as f:
        return list(csv.DictReader(f))


def samples(t,arms,n):
    assert t["kind"]=="time" and t["inner"]==1 and len(t["order"])==n
    s = t["samples"]
    assert set(arms)==set(s) and all(sorted(row)==sorted(s) for row in t["order"])
    assert all(len(v)==n and all(isfinite(q) and q>0 for q in v) for v in s.values())
    return s


def ratios(s,arm):
    return sorted(x/y for x,y in zip(s[arm],s["old"],strict=True))


def kernel(groups,r,arms,rollback=False):
    start, = [q for q in groups if q["kind"]=="case"]
    checks = [q for q in groups if q["kind"]=="check"]
    assert len(checks)==4 and {t["stage"] for t in checks} >= {"captured","initial","graph"}
    assert all(t["run"]==r for t in groups)
    for q in checks:
        assert q["valid"] and q["intact"] and set(q["wrong"])==set(arms)
        assert not any(q["wrong"].values())
        assert q["margin"] if rollback else q["metadata"] and q["guards"]
    assert groups[-1]["kind"]=="finish" and groups[-1]["valid"]
    row, = [q for q in groups if q.get("phase")=="graph"]
    assert row["prep"]=="evict"
    timing=samples(row,arms,31)
    if r:
        aa=median(ratios(timing,"aa"))
        gap=median(x-y for x,y in zip(timing["aa"],timing["old"],strict=True))
        assert 1/1.05<=aa<=1.05 or abs(gap)<2
    return start["params"],timing


def public():
    grouped=defaultdict(list)
    for r in RUNS:
        for q in source("ort/ort",r):
            if q["pr"]==11053:
                grouped[r,q["index"]].append(q)
    assert len(grouped)==3*60
    data={}
    for j in range(60):
        runs=[kernel(grouped[r,j],r,("old","aa","new")) for r in RUNS]
        cfg=runs[0][0]
        assert all(c==cfg for c,t in runs) and cfg["index"]==j
        dev=cfg["public"]
        held=cfg["core"] and not cfg["dev"]
        assert not (dev and held)
        if not dev and not held:
            continue
        v=[ratios(t,"new") for c,t in runs]
        lo=min(x[10] for x in v[1:])
        hi=max(x[20] for x in v[1:])
        data[j]=dict(public=dev,lower=lo,upper=hi,ratio=median(median(x) for x in v),
                     harmed=int(lo>1.20),**{"ratio"+str(r):median(v[r]) for r in RUNS})
    dev=[t for t in data.values() if t["public"]]
    held=[t for t in data.values() if not t["public"]]
    assert sorted(t["public"] for t in dev)==list(range(1,19)) and len(held)==16
    assert all(t["upper"]<1 for t in dev) and sum(t["harmed"] for t in held)==4
    speed=[1/geometric_mean(t["ratio"+str(r)] for t in dev) for r in RUNS]
    print("A. All 18 public inputs faster. Geomean speedups",*(round(x,4) for x in speed))
    print("   4/16 held regressions, indices",sorted(j for j,t in data.items() if t["harmed"]))
    return data


def controls():
    grouped=defaultdict(list)
    for r in RUNS:
        for q in source("rollback/tile",r):
            if 10<=q["index"]<=12:
                grouped[r,q["index"]].append(q)
    assert len(grouped)==9
    data={}
    for j,(n,grid) in enumerate(zip(WIDTHS,GRIDS),10):
        values=defaultdict(list)
        for r in RUNS:
            g=grouped[r,j]
            p,t=kernel(g,r,("old","new","fix","aa","from_input","from_output"),True)
            assert p["dtype"]=="f32" and json.loads(p["shape"])==[1,1,n]
            assert json.loads(p["out"])==[1,512,n] and p["blocks"]==grid
            setup,=[q["commands"] for q in g if q["kind"]=="setup"]
            for arm,width in (("input",grid),("output",(512*n+1023)//1024)):
                name="from_"+arm
                cmd,=setup[name]
                assert cmd["kind"]==cmd["status"]==0 and "From"+arm.title() in cmd["kernel"]
                assert cmd["grid"]==[width,1,1] and cmd["block"]==[256,1,1]
                values[arm+"_us"].append(median(t[name]))
        data[j]={k:median(x) for k,x in values.items()}
        print("B.",n,"FP32, input grid",grid,"input/output microseconds",
              *(round(q,4) for q in data[j].values()))
    return data


def interval7(values):
    # Exact percentile interval for bootstrap medians of 7 requests.
    a=sorted(values)
    assert len(a)==7
    def quantile(p):
        for i,t in enumerate(a,1):
            m=sum(comb(7,k)*i**k*(7-i)**(7-k) for k in range(4,8))
            if m*40>=p*7**7:
                return t
        raise AssertionError
    return a[3],quantile(1),quantile(39)


def deployment():
    requests=defaultdict(dict)
    grids=Counter()
    for i,sites in SITES.items():
        arms=["old","new","aa","fix","stock"]+(["first","last","half"] if sites>1 else [])
        for r in RUNS:
            grouped=defaultdict(list)
            for t in source("zoo_replay/"+str(i),r):
                if "request" in t:
                    grouped[t["batch"],t["size"],t["request"]].append(t)
            for (b,n,j),g in grouped.items():
                assert all(t["entry"]==i and t["run"]==r for t in g)
                checks=[t for t in g if t.get("scope")=="model"]
                assert [t["stage"] for t in checks]==["before","after"]
                assert all(t["valid"] and all(x["exact"] for x in t["checks"]) for t in checks)
                row,=[t for t in g if t.get("phase")=="model"]
                assert row["prep"]=="warm" and len(row["counts"])==sites
                s=samples(row,arms,21)
                for m in row["counts"]:
                    assert m["calls"]==21*(len(arms)-1)==sum(m["hist"])
                    assert m["hist"][2]==21
                if i==10 and b==4 and n in WIDTHS:
                    assert m["shape"]==[1,1,n] and m["repeats"]==[4,n,1] and m["out"]==[4,n,n]
                    assert m["width"]==8 and m["hist"]==[42,21,21]
                    for meta in (t for t in g if t["kind"]=="local" and t["copies"]==1):
                        grids[r,n]+=1
                        assert meta["nodes"]["new"]["grid"]==[GRIDS[WIDTHS.index(n)],1,1]
                target=requests[i,b,n,r]
                assert j not in target
                target[j]={k:median(ratios(s,k)) for k in (*ARMS,"aa")}
    data={}
    for i,b,n in sorted({key[:3] for key in requests}):
        points=defaultdict(list)
        for r in RUNS:
            t=requests[i,b,n,r]
            assert set(t)==set(range(7))
            if r:
                assert abs(median(v["aa"] for v in t.values())-1)<.01
                for arm in ARMS:
                    points[arm].append(interval7(v[arm] for v in t.values()))
        for arm,bands in points.items():
            lo=min(t[1] for t in bands)
            hi=max(t[2] for t in bands)
            ratio=median(t[0] for t in bands)
            assert lo>1.01 or .99<=lo<=hi<=1.01
            data[i,b,n,arm]=dict(ratio=ratio,lower=lo,upper=hi)
        if i==10 and b==4 and n in WIDTHS:
            print("C.",n,"T5 decoder, new/fix vs old (%)",
                  *(round((data[i,b,n,k]["ratio"]-1)*100,4) for k in ARMS))
    assert grids==Counter((r,n) for r in RUNS for n in WIDTHS)
    assert len(requests)==3*32 and len(data)==2*32
    assert Counter(a for (*_,a),t in data.items() if t["lower"]>1.01)==Counter(new=4)
    print("   32 model settings, 4 slower before repair, all 32 within 1% after repair")
    return data


def compare(measured,published):
    assert measured.keys()<=published.keys()
    for key,v in measured.items():
        for col,a in v.items():
            assert isclose(a,float(published[key][col]),abs_tol=1e-12,rel_tol=1e-12),(key,col)


def main():
    if not __debug__:
        raise RuntimeError("Run without -O to retain all checks")
    a,b,c=public(),controls(),deployment()
    compare(a,{int(t["index"]):t for t in table("ort_cells")
               if t["pr"]=="11053" and t["phase"]=="graph" and t["relation"]=="primary"})
    compare(b,{int(t["index"]):t for t in table("rollback_cases") if t["phase"]=="graph"})
    compare(c,{(int(t["entry"]),int(t["batch"]),int(t["size"]),t["arm"]):t for t in table("zoo_transport")})
    print("Verified against three published tables")


if __name__=="__main__":
    main()
