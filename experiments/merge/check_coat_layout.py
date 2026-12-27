"""Reconstruct all layout selections from the 15 original logs with Python alone."""
from collections import Counter,defaultdict
import csv
from fractions import Fraction as F
import gzip
import json
from math import isclose,comb
from pathlib import Path
from statistics import median

ROOT=Path(__file__).resolve().parent/"results"
GROUP=("model","batch","dtype")
VERSIONS=(("old","aa"),("new","twin"))
LAYOUTS=("together","split")


def table(name):
    with (ROOT/"tables"/("coat_layout_"+name+".csv")).open(newline="") as f:
        return list(csv.DictReader(f))


def identifier(d):
    return tuple(str(d[k]) for k in GROUP)


def eq(x,y):
    assert isclose(float(x),float(y),rel_tol=1e-11,abs_tol=1e-11)


def valid(s):
    return s["finite"] and s["rel_l2"]<=.005 and s["top"]


def batches():
    trials=defaultdict(list)
    files=sorted((ROOT/"coat").glob("*.jsonl.gz"))
    assert len(files)==15
    for path in files:
        with gzip.open(path,"rt") as f:
            z=list(map(json.loads,f))
        assert z[-1]["kind"]=="done" and not z[1]["smoke"] and z[1]["pr"]==38602
        assert all(x["hw"]["other"]==0 for x in z if "hw" in x)
        for x in z:
            if x["kind"] in ("matched","logits") or (x["kind"]=="time" and x["phase"]=="model"):
                trials[identifier(x),x["run"],x["request"]].append(x)
    rows=table("requests")
    assert len(trials)==len(rows)==540
    ledger={(identifier(t),int(t["run"]),int(t["request"])):t for t in rows}
    assert ledger.keys()==trials.keys()
    out=defaultdict(dict)
    for (cell,r,j),part in trials.items():
        y=ledger[cell,r,j]
        pair,=[t for t in part if t["kind"]=="matched"]
        scores=[t for t in part if t["kind"]=="logits"]
        bench,=[t for t in part if t["kind"]=="time"]
        assert len(scores)==2 and {t["layout"] for t in scores}==set(LAYOUTS)
        chosen=sum(VERSIONS,())
        ok=all(valid(pair["layouts"][k]) for k in chosen)
        ok=ok and all(valid(t["parent"][k]) and t["quality"][k]["valid"] for t in scores for k in chosen)
        stock=all(valid(t["reference"][k]) for t in scores for k in chosen)
        assert ok==int(y["comparable"]) and stock==int(y["native"])
        x={a:[F(str(v)) for v in s] for a,s in bench["samples"].items()}
        assert len(x)==14 and all(len(v)==21 and min(v)>0 for v in x.values())
        sides=[a+"-"+b for a in LAYOUTS for b in chosen]
        assert all(set(sides)<=set(v) for v in bench["order"]) and len(bench["order"])==21
        def ratio(k,l):
            return [v/u for v,u in zip(x[k],x[l])]
        values={}
        for names in VERSIONS:
            for left in names:
                for right in names:
                    values[left+"_"+right]=median(ratio("split-"+left,"together-"+right))
        for layout in LAYOUTS:
            values[layout+"_aa"]=median(ratio(layout+"-aa",layout+"-old"))
        first=ratio("together-old","together-new")
        second=ratio("split-old","split-new")
        values["speedup"]=median(a/b for a,b in zip(first,second))
        for k,v in values.items():
            eq(v,y[k])
        out[cell][r,j]=dict(**values,comparable=ok,native=stock)
    return out


def decision(lo,hi,numeric,control):
    if not numeric:
        return "invalid"
    if not control:
        return "unstable"
    if lo>F(101,100):
        return "together"
    if hi<F(99,100):
        return "split"
    return "bounded" if lo>F(99,100) and hi<F(101,100) else "open"


def main():
    assert sum(comb(18,i) for i in range(2))*20*320<=2**18
    data=batches()
    settings=table("settings")
    assert len(settings)==20 and {identifier(x) for x in settings}==data.keys()
    for x in settings:
        raw=data[identifier(x)]
        assert len(raw)==27
        def by_run(k,r):
            return sorted(raw[r,j][k] for j in range(9))
        def pick(key):
            f=by_run(key,0)[4]
            return "split" if f<1 else "together" if f>1 else "tie"
        numeric=all(t["comparable"] for t in raw.values())
        control=all(F(100,101)<=by_run(mode+"_aa",r)[4]<=F(101,100) for mode in LAYOUTS for r in (1,2))
        assert numeric==int(x["valid"]) and control==int(x["stable"])
        assert int(x["native"])==all(t["native"] for t in raw.values())
        for tag,names in zip(("parent","merge"),VERSIONS):
            ref=names[0]+"_"+names[0]
            eq(x[tag+"_ratio"],median(by_run(ref,r)[4] for r in (1,2)))
            assert x["pick_"+tag]==pick(ref)
            for extra in ("","control_"):
                arms=[a+"_"+b for a in names for b in names] if extra or tag=="parent" else [ref]
                for pooled in ("","joint_"):
                    seq=([sorted(by_run(k,1)+by_run(k,2)) for k in arms] if pooled
                         else [by_run(k,r) for k in arms for r in (1,2)])
                    lo=min(z[1] for z in seq)
                    hi=max(z[-2] for z in seq)
                    field=tag+"_"+extra+pooled
                    assert x[field+"better"]==decision(lo,hi,numeric,control)
                    eq(x[field+"lo"],lo)
                    eq(x[field+"hi"],hi)
        assert x["pick_speedup"]==pick("speedup")
        assert int(x["reversal"])==({x["parent_better"],x["merge_better"]}==set(LAYOUTS))
    decisions=table("choices")
    assert len(decisions)==24
    for row in decisions:
        q=[t for t in settings if row["sample"]=="matched" or int(t["native"])]
        prefix=("control_" if int(row["controls"]) else "")+("joint_" if int(row["joint"]) else "")
        counts=Counter()
        for t in q:
            choice=t["pick_"+row["basis"]]
            fastest=t["merge_"+prefix+"better"]
            outcome=("tie" if choice=="tie" else fastest if fastest not in LAYOUTS
                     else "faster" if choice==fastest else "slower")
            assert t[prefix+"use_"+row["basis"]]==outcome
            counts[outcome]+=1
        assert len(q)==int(row["tested"]) and int(row["reversals"])==sum(int(t["reversal"]) for t in q)
        assert all(int(row[k])==v for k,v in counts.items())
    print("Verified 540 matched batches and 24 layout selection summaries")
    print("Speedup-based choices",Counter(t["use_speedup"] for t in settings))


if __name__=="__main__":
    main()
