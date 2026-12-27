"""Independent standard-library audit of the unit-reversal interventions.

No GPU, build system or imports from the study. Rebuild the held widths,
pair decisions and observed launch classes. Validate the recorded code
section hashes, without reconstructing object files in the archive.
"""
from collections import Counter,defaultdict
import csv
from fractions import Fraction as F
import gzip
import json
from math import comb,isclose
from pathlib import Path
from random import Random
from statistics import median


HERE=Path(__file__).resolve().parent
RAW=HERE/"results"
A,B=45312,77098
PREDICT={A:{266240,288768,323584,348160},B:{49152,57344,73728,90112}}
PATHS={"native":("new","old"),"copy":("copy","new")}
TOP=dict(**PATHS,cap1=("c1","old"),cap2=("c2","old"),cap5=("c5","old"),
         lowering=("c1","c2"),widening=("c2","c1"))
NORM=dict(**PATHS,narrow=("four","old"),fallback=("split","old"),unaligned=("shift1","old"),
          half=("shift4","old"),disabling=("split","new"),alias4=("shift4","four"),alias1=("shift1","split"))
THRESHOLD=F(6,5)
FASTER=F(10,11)


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def table(name):
    return read(RAW/"tables"/("unit_dispatch_"+name+".csv"))


def ok(x,y):
    assert isclose(float(x),float(y),rel_tol=1e-13,abs_tol=1e-12),(x,y)


def route(t,a):
    p=t["pr"]
    if a in ("old","aa"):
        return "old"
    if p==A:
        return ("c2" if t["k"]>=10 else "c1") if a in ("new","copy") else a
    m,n=t["m"],t["n"]
    if n%4 or a in ("shift1","split"):
        return "split"
    if a in ("four","shift4") or n%8 or m>1024 or m*32>n:
        return "v4"
    return "v8"


def check_path(t,events):
    same={}
    required=("old","aa","new","copy")
    assert set(events)==set(required+(("c1","c2","c5") if t["pr"]==A else ("shift1","shift4","four","split")))
    for a,group in events.items():
        k=route(t,a)
        signature=sorted((node["kernel"],node["grid"],node["block"],node["shared"]) for node in group)
        assert signature==same.setdefault(k,signature)
        assert all(u["kind"]==u["status"]==0 and min(u["block"]+u["grid"])>0 for u in group)
        assert len(group)==(2 if k=="split" else 1)
        name=" ".join(u["kernel"] for u in group)
        if k=="split":
            assert "RowwiseMomentsCUDAKernel" in name and "RMSNormForwardCUDAKernel" in name
        elif k.startswith("v"):
            assert "vectorized_rms_norm_kernel" in name and ("fLi"+k[1]+"E") in name
        elif k.startswith("c"):
            assert "KeMatrixTopKIfLi"+k[1]+"E" in name


def stats(a,b):
    times=sorted(F(y,x) for x,y in zip(a,b,strict=True))
    gaps=sorted(y-x for x,y in zip(a,b,strict=True))
    return times,gaps


def read_raw(p,r,build,sections,cases):
    path=(HERE/"attempts/unit_dispatch_preflight" if r==3 else RAW/"unit_dispatch")/f"{p}-{r}.jsonl.gz"
    with gzip.open(path,"rt") as f:
        allrows=[json.loads(s) for s in f]
    h,plan=allrows[:2]
    assert all(v["hw"]["other"]==0 for v in allrows if "hw" in v)
    assert h["seed"]==p*41009+271412+r*120371 and plan["smoke"]==(r==3)
    assert plan["controls"]==build and plan["sections"]==sections
    assert plan["builds"]==[v for v in read(RAW/"framework_builds.csv") if int(v["pr"])==p]
    assert allrows[-1]["kind"]=="done" and allrows[-2]["kind"]=="complete"
    chunks=defaultdict(list)
    for e in allrows[2:-2]:
        assert (e["pr"],e["run"])==(p,r)
        chunks[e["index"]].append(e)
    order=list(range(48 if p==A else 80))
    Random(h["seed"]+273).shuffle(order)
    assert list(chunks)==order and allrows[-2]["count"]==len(order)
    failures=[]
    found={}
    stamps={}
    for i,seq in chunks.items():
        t=seq[0]["params"]
        assert {k:str(v) for k,v in t.items()}==cases[p,i]
        assert seq[0]["shared"] and seq[0]["input_seed"]==h["seed"]+197*t["group"]+11
        if p==A:
            assert stamps.setdefault(t["group"],seq[0]["signature"])==seq[0]["signature"]
        else:
            offsets=seq[0]["scale_alignment"]
            assert all(x=={"shift1":2,"shift4":8}.get(k,0) for k,x in offsets.items())
        nodes=seq[2]["nodes"]
        check_path(t,nodes)
        active=[u for u in seq if u["kind"]=="check"]
        for z in active:
            assert set(z["checks"])==set(nodes)
            eq=all(z["equal"].values())
            gold=all(v["ok"] for w in z["checks"].values() for v in w["checks"].values())
            assert z["valid"]==(eq and gold and z["intact"] and z["guards"])
        good=all(w["valid"] for w in active)
        assert good==seq[-1]["valid"]
        if not good:
            failures.append(i)
        clocks=[u for u in seq if u["kind"]=="time"]
        assert len(clocks)==(0 if r==3 or not all(q["valid"] for q in active[:2]) else 2)
        assert len(active)==2+len(clocks)
        raw={}
        for item in clocks:
            phase=item["phase"]
            assert item["prep"]==dict(repeat="repeat",cold="evict")[phase]
            assert len(item["order"])==31 and all(sorted(v)==sorted(item["samples"]) for v in item["order"])
            data={}
            for label,values in item["samples"].items():
                a=label.removeprefix("edit_")
                exact=[F(str(u))*1000000 for u in values]
                assert len(values)==31 and min(exact)>0 and all(x.denominator==1 for x in exact)
                data[a]=[x.numerator for x in exact]
            assert set(data)==set(nodes) and phase not in raw
            raw[phase]=data
        found[i]=(t,good,raw)
    assert failures==allrows[-2]["failures"]
    return found


def classify(lo,hi):
    if lo>THRESHOLD: return "loss"
    if hi<FASTER: return "gain"
    if lo>FASTER and hi<F(11,10): return "inside"
    return "open"


def assess(data,num,den,record):
    valid=all(g for g,s in data)
    assert valid==int(record["valid"])
    if not valid:
        assert record["label"]==record["joint_label"]=="invalid"
        return
    stable=True
    all_pairs=[]
    for r,(_,v) in enumerate(data):
        raw,delta=stats(v["old"],v["aa"])
        ok(record[f"control{r}"],raw[15])
        if r:
            stable&=F(20,21)<=raw[15]<=F(21,20) or abs(delta[15])<2000000
            for a in ([den,"aa"] if den=="old" else [den]):
                all_pairs.append(stats(v[a],v[num]))
        ok(record[f"ratio{r}"],stats(v[den],v[num])[0][15])
    ok(record["ratio"],median(float(stats(v[den],v[num])[0][15]) for g,v in data[1:]))
    assert int(record["stable"])==stable
    for j,k,keys in ((10,"",("lo","hi","dlo")),(2,"joint_",("low","high","dlow"))):
        mins=min(rr[j] for rr,d in all_pairs)
        maxs=max(rr[-j-1] for rr,d in all_pairs)
        gap=min(d[j] for rr,d in all_pairs)
        for key,value in zip(keys,[mins,maxs,F(gap,1000000)],strict=True):
            ok(record[key],value)
        verdict=classify(mins,maxs) if stable else "unstable"
        assert record[k+"label"]==verdict
        assert int(record[k+"plus2"])==(verdict=="loss" and gap>2000000)


def main():
    assert __debug__
    assert sum(comb(31,i) for i in range(3))*36864*20<=2**31
    assert sum(comb(31,i) for i in range(4))*36864*20>2**31
    build=read(RAW/"unit_dispatch_builds.csv")
    sections=read(RAW/"unit_dispatch_sections.csv")
    assert {int(u["pr"]) for u in sections}=={A,B}
    assert all(q["historical"]==q["control"] and int(q["size"])>0 for q in sections)
    plan={(int(t["pr"]),int(t["index"])):t for t in read(HERE/"unit_dispatch_grid.csv")}
    assert len(plan)==128
    prior={(int(t["pr"]),int(t["n"])) for t in read(HERE/"framework_grid.csv")}
    prior.update((int(t["pr"]),int(json.loads(t["params"])["n"])) for t in read(HERE/"neighbors_grid.csv")
                 if int(t["pr"]) in (A,B))
    for p in (A,B):
        assert {int(t["base"]) for (a,i),t in plan.items() if a==p and t["topic"]=="predict"}==PREDICT[p]
        assert all((a,int(t["n"])) not in prior for (a,i),t in plan.items() if a==p and t["topic"]=="predict")
    effects={(int(v["pr"]),int(v["index"]),v["phase"],v["comparison"]):v for v in table("effects")}
    assert len(effects)==2112
    for p in (A,B):
        records=[read_raw(p,r,build,sections,plan) for r in range(4)]
        for idx in records[0]:
            for mode in ("cold","repeat"):
                cases=[(v[idx][1],v[idx][2].get(mode)) for v in records]
                for key,(a,b) in (TOP if p==A else NORM).items():
                    line=effects[p,idx,mode,key]
                    assert line["route"]==route(records[0][idx][0],a)
                    assess(cases[:3] if cases[3][0] else [(False,None)],a,b,line)
    groups=defaultdict(list)
    for s in table("pairs"):
        p=int(s["pr"])
        before,after=int(s["start"]),int(s["end"])
        a,b=plan[p,before],plan[p,after]
        assert a["step"]=="0" and a["group"]==b["group"] and b["step"]==s["step"]
        stage="other_side" if p==B and b["step"]=="-1" and a["topic"]=="predict" else a["topic"]
        assert stage==s["topic"]
        for prefix in ("","joint_"):
            def label(idx,k):
                return effects[p,idx,s["phase"],k][prefix+"label"]
            won=label(before,"native")=="gain"
            lost=label(after,"native")=="loss"
            same=label(before,"copy")==label(after,"copy")=="inside"
            force=won and label(before,"cap1" if p==A else "fallback")=="loss"
            if p==A:
                repair=lost and label(after,"cap2")=="gain"
                assert int(s[prefix+"regained"])==repair
            else:
                repair=won and label(before,"unaligned")=="loss" and label(before,"alias1")=="inside"
            assert int(s[prefix+"induced"])==force
            assert int(s[prefix+"reversal"])==(won and lost)
            assert int(s[prefix+"complete"])==(won and lost and same and force and repair)
        groups[p,s["phase"],stage].append(s)
    assert len(groups)==14 and sum(map(len,groups.values()))==104
    for row in table("summary"):
        values=groups.pop((int(row["pr"]),row["phase"],row["topic"]))
        assert len(values)==int(row["total"])
        for name in ("reversal","copied","complete","induced","regained","shifted","alias","narrow_gain","joint_complete"):
            if row[name]:
                assert int(row[name])==sum(int(t[name]) for t in values)
    assert not groups
    print("Checked intervention draws, 128 cases, 2,112 comparisons, 104 pairs and 14 summaries.")


if __name__=="__main__":
    main()
