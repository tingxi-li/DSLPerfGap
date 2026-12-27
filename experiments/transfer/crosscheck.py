"""Independent stdlib re-read. No numpy, reader, layout or analysis imports.

Rescore paired samples directly in the raw logs. Cross-check the numerical
effects and key predictions instead of rerunning the same analysis pipeline.
"""
import csv
import gzip
import json
import math
from collections import Counter
from pathlib import Path
from statistics import mean, median

BASE=Path(__file__).resolve().parent
RAW=BASE/"results"/"raw"
METHOD={"joint":3,"sign":10,"ordinary":11}
GOOD,BAD,OPEN,INVALID="support","refute","unresolved","invalid"


def read(src):
    with src.open(newline="") as f:
        return list(csv.DictReader(f))


def same(x,y):
    assert math.isclose(float(x),float(y),abs_tol=1e-11,rel_tol=1e-11), (x,y)


def compare(table):
    settings=read(BASE/"settings.csv")
    changes=list(dict.fromkeys(v["case"] for v in settings))
    assert len(changes)==11
    pairs={(p["case"],p["pair"]):(int(p["a"]),int(p["b"])) for p in read(BASE/"pairs.csv")}
    assert len(pairs)==106
    elapsed={}
    probe={}
    for c in changes:
        for r in range(3):
            with gzip.open(RAW/f"{c}-{r}.jsonl.gz","rt") as f:
                for line in f:
                    row=json.loads(line)
                    if row["kind"]=="time":
                        elapsed[c,r,row["phase"]]=row["samples"]
                    if row["kind"]=="trace":
                        probe[c,r,row["index"],row["arm"]]=row
    assert len(elapsed)==66
    bounds={}
    n=0
    for item in read(table/"effects.csv"):
        c,s,key,u=item["case"],item["scope"],item["key"],item["unit"]
        parts=item["metric"].split("/")
        by_process=[[],[],[]]
        for r in range(3):
            data=elapsed[c,r,s]
            for ref in (["old","aa"] if "base" in parts else ["old"]):
                names=[ref if name=="base" else name for name in parts]

                def fetch(idx):
                    left=data[f"{idx}:{names[0]}"]
                    if len(names)==1:
                        return left
                    right=data[f"{idx}:{names[1]}"]
                    if u=="delta_us":
                        return [a-b for a,b in zip(left,right,strict=True)]
                    return [a/b for a,b in zip(left,right,strict=True)]

                def interaction(target):
                    a,b=pairs[c,target]
                    return [b0/a0 for a0,b0 in zip(fetch(a),fetch(b),strict=True)]

                if item["at"]=="setting":
                    ar=fetch(key)
                elif u=="log_gap":
                    ar=[abs(math.log(main))-abs(math.log(ctrl)) for main,ctrl in
                        zip(interaction("primary"),interaction(key),strict=True)]
                else:
                    ar=interaction(key)
                assert len(ar)==31
                by_process[r].append(sorted(ar))
        loc=[mean(z[15] for z in group) for group in by_process]
        same(loc[0],item["screen"])
        same(loc[1],item["process1"])
        same(loc[2],item["process2"])
        same(mean(loc[1:]),item["mean"])
        ranks=by_process[1]+by_process[2]
        assert int(item["tails"])==len(ranks)*2
        n+=len(ranks)*2
        for mode,rank in METHOD.items():
            low=min(v[rank-1] for v in ranks)
            high=max(v[31-rank] for v in ranks)
            same(low,item[mode+"_lo"])
            same(high,item[mode+"_hi"])
            token=(c,s,mode,key,item["metric"],u)
            assert token not in bounds
            bounds[token]=(low,high)
    assert n==int(read(table/"tails.csv")[0]["tails"])==58840
    assert len(bounds)==39276

    def conjunction(v):
        for label in [INVALID,BAD,OPEN]:
            if label in v:
                return label
        return GOOD

    evidence=read(table/"evidence.csv")
    assert len(evidence)==1272
    checked=Counter()
    for row in evidence:
        c,s,mode,pk=(row[x] for x in ["case","scope","method","pair"])
        practical=int(row["absolute"])==2
        a,b=pairs[c,pk]
        def span(t,metric,unit="ratio"):
            return bounds[c,s,mode,str(t),metric,unit]
        def stable(ids):
            for r in (1,2):
                series=elapsed[c,r,s]
                for t in ids:
                    p=series[f"{t}:old"]
                    q=series[f"{t}:aa"]
                    ratio=median(y/x for x,y in zip(p,q))
                    delta=median(y-x for x,y in zip(p,q))
                    if abs(delta)>=2 and not 1/1.05<=ratio<=1.05:
                        return False
            return True
        ok=stable((a,b))
        assert int(row["stable"])==ok
        def right(L,H,value):
            if H<=value:
                return BAD
            return OPEN if L<=value else GOOD
        def left(L,H,value):
            return right(-H,-L,-value)
        def faster(t,name):
            tests=[left(*span(t,name),1/1.10)]
            if practical:
                tests.append(left(*span(t,name,"delta_us"),-2))
            return conjunction(tests)
        def slower(t,name):
            tests=[right(*span(t,name),1.20)]
            if practical:
                tests.append(right(*span(t,name,"delta_us"),2))
            return conjunction(tests)
        def flat(t,name):
            l,h=span(t,name)
            if h<1/1.10 or l>1.10:
                return BAD
            return GOOD if l>=1/1.10 and h<=1.10 else OPEN
        def check(field,pred,valid=ok):
            assert row[field]==(pred if valid else INVALID),(c,pk,s,mode,field,row[field],pred,valid)
            checked[field]+=1
        name="new/base"
        for end,t in (("A",a),("B",b)):
            check(f"native_{end}_gain",faster(t,name))
            check(f"native_{end}_loss",slower(t,name))
        r1=conjunction((faster(a,name),slower(b,name)))
        r2=conjunction((faster(b,name),slower(a,name)))
        check("reversal",GOOD if GOOD in [r1,r2] else OPEN if OPEN in [r1,r2] else BAD)
        if c=="goai":
            if pk=="primary":
                l,h=span(b,name)
                check("native_prediction",GOOD if h<=1.2 else BAD if l>1.2 else OPEN)
            continue
        lane=row["family"]=="L"
        idir=right(*span(pk,name,"I"),1.20) if lane else left(*span(pk,name,"I"),1/1.20)
        check("native_direction",idir)
        if pk=="primary":
            if lane:
                end=[faster(a,name)]
                if c in ("ggml","scx"):
                    end.extend([flat(b,name),slower(b,"always/base"),slower(b,"always/new")])
                else:
                    end.append(slower(b,name))
            else:
                end=[faster(b,name)]
                if c!="foundry":
                    end.append(faster(a,name) if c=="ort" else flat(a,name))
            check("native_prediction",conjunction(end+[idir]))
        target=True
        for r in (1,2):
            if lane and pk=="primary":
                for arm,count_A,count_B in [("w1",32,32),("w4",32,8),("w32",32,1),("p1",1,1),("p4",4,1)]:
                    for i,parts_per_warp in [(a,count_A),(b,count_B)]:
                        ctr=probe[c,r,i,arm]
                        target &= ctr["blocks"]==512 and ctr["hits"]==4096*parts_per_warp
            if not lane and pk in ("primary","fixed_work","fixed_steps"):
                y,h,d,active=("y1","y8","idle1",16) if pk=="primary" else ("y2","y32","idle2",8)
                pb=[probe[c,r,b,u] for u in [y,h,d]]
                target &= [p["blocks"] for p in pb]==[active,128,active]
                target &= min(probe[c,r,a,u]["sms"] for u in (h,y))>=98
                target &= pb[1]["sms"]>=2*max(p["sms"] for p in (pb[0],pb[2]))
        assert target==bool(int(row["target"]))
        if lane:
            rescue="w4/w32"
            terms=[slower(b,"w32/w1"),right(*span(pk,"w32/w1","I"),1.20)]
            checks=[faster(b,name) for name in ("w4/p4","w1/p1")]
            check("packing",conjunction(checks),ok and target)
        else:
            legacy=pk.startswith("fixed_")
            rescue="y32/y2" if legacy else "y8/y1"
            terms=[faster(b,"y32/idle2" if legacy else "y8/idle1")]
        terms.extend([faster(b,rescue),left(*span(pk,rescue,"I"),1/1.1)])
        check("component",conjunction(terms),ok and target)
        if pk=="primary":
            ctrl=["scale_short","scale_long"] if lane else ["high"]
            gap=[right(*span(p,"w32/w1" if lane else rescue,"log_gap"),0) for p in ctrl]
            check("specificity",conjunction(gap),ok and target and all(stable(pairs[c,p]) for p in ctrl))
    print(f"Independent check passed on {len(bounds)} intervals and {sum(checked.values())} decisions")
    if not (table/"steps.csv").exists():
        return
    num_steps=0
    for row in read(table/"steps.csv"):
        c,s,key,metric=(row[t] for t in ("case","scope","key","step"))
        lane=row["family"]=="L"
        def compute(i,r):
            names=("w32","p4","w4") if lane else ("y1","y2","y8")
            series=[elapsed[c,r,s][str(i)+":"+n] for n in names]
            def step(t,m,u):
                if metric=="pack_minus_narrow_us":
                    return 2*m-t-u
                left,right=(t,m) if metric.startswith(("narrow","first")) else (
                    (m,u) if metric.startswith(("pack","further")) else (t,u))
                return left-right if metric.endswith("_us") else right/left
            return [step(*z) for z in zip(*series,strict=True)]
        vals=[]
        for r in range(3):
            if row["type"]=="setting":
                z=compute(key,r)
            else:
                a,b=pairs[c,key]
                z=[y/x for x,y in zip(compute(a,r),compute(b,r),strict=True)]
            vals.append(sorted(z))
        same(row["screen"],vals[0][15])
        same(row["mean"],(vals[1][15]+vals[2][15])/2)
        for method,i in METHOD.items():
            same(row[method+"_lo"],min(z[i-1] for z in vals[1:]))
            same(row[method+"_hi"],max(z[-i] for z in vals[1:]))
        num_steps+=1
    assert num_steps==2420 and 4*num_steps+n==int(read(table/"descriptive_tails.csv")[0]["total"])
    primary_rows={r["case"]:r for r in read(table/"primary.csv")}
    assert len(primary_rows)==11
    for q in read(table/"transfer.csv"):
        if (q["method"],q["scope"],q["absolute"],q["pair"])!=("joint","evict","0","primary"):
            continue
        cases=q["cases"].split()
        assert len(set(cases))==int(q["n"])==len(cases)
        if q["group"]!="planned":
            assert not set(cases)&{"goai","flash"}
        if q["group"]=="fresh":
            assert set(cases)=={"ferrum","luminal","locus","scx","tona","foundry"}
        verdicts=Counter(primary_rows[k][q["test"]] for k in cases)
        for name in [GOOD,BAD,OPEN,INVALID]:
            assert int(q[name])==verdicts[name]
    print("Reconciled",num_steps,"supplementary effects and the primary exclusion summaries")
    if not (table/"grid.csv").exists():
        return
    def endpoint(k,s,i,name,absolute):
        lo,hi=bounds[k,s,"joint",i,name,"ratio"]
        dl,dh=bounds[k,s,"joint",i,name,"delta_us"]
        if lo>1.20 and (not absolute or dl>2):
            return "loss"
        if hi<1/1.10 and (not absolute or dh<-2):
            return "gain"
        return "other"
    grid=read(table/"grid.csv")
    assert len(grid)==66
    for t in grid:
        k=t["case"]
        ss=("evict","immediate") if t["scope"]=="both" else [t["scope"]]
        for state,target in (("gain","fast_ids"),("loss","slow_ids")):
            ids=[z["index"] for z in settings if z["case"]==k and
                 all(endpoint(k,s,z["index"],"new/base",int(t["absolute"]))==state for s in ss)]
            assert ids==t[target].split()
    for t in read(table/"agreement.csv"):
        if t["subset"] not in {"all","secondary","fresh"}:
            continue
        count=Counter()
        positive=Counter()
        for v in settings:
            k,i=v["case"],v["index"]
            if primary_rows[k]["family"]!="L":
                continue
            if t["subset"]=="secondary" and int(i) in pairs[k,"primary"]:
                continue
            if t["subset"]=="fresh" and k=="ggml":
                continue
            state,w,narrow=[endpoint(k,t["scope"],i,metric,int(t["absolute"]))
                            for metric in ["new/base","w32/w1","w4/w32"]]
            if state==t["endpoint"]:
                count[k]+=1
                if ((w=="loss" or t["pattern"]=="narrow_gain") and
                    (narrow=="gain" or t["pattern"]=="wide_loss")):
                    positive[k]+=1
        assert (sum(count.values()),sum(positive.values()))==(int(t["n"]),int(t["matches"]))
        same(mean(positive[k]/n for k,n in count.items()),t["per_pr"])
    print("Reconciled all PR endpoint sets and study-wide alignment counts")
    path_rows=read(table/"guard_paths.csv")
    wide=read(table/"wide_paths.csv")
    assert len(path_rows)==200 and len(wide)==10
    for t in path_rows:
        k,s,i=t["case"],t["scope"],t["index"]
        n=int(t["length"])
        guarded=(k=="scx" and n<=8 or k=="ggml" and n<32)
        assert int(t["uses_warp"])==int(not guarded)
        for margin,name in ((0,"dual"),(2,"dual2")):
            expected=(endpoint(k,s,i,"w32/w1",margin)=="loss" and endpoint(k,s,i,"w4/w32",margin)=="gain")
            assert int(t[name])==int(expected)
        assert (t["loss2"]=="1")==(endpoint(k,s,i,"always/new",2)=="loss")
        assert (t["state"]=="loss")==(endpoint(k,s,i,"always/new",0)=="loss")
        for u,field in (("ratio","wide"),("delta_us","delta_us")):
            lo,hi=bounds[k,s,"joint",i,"always/new",u]
            same(lo,t[field+"_lo"])
            same(hi,t[field+"_hi"])
    for t in wide:
        k,s=t["case"],t["scope"]
        a,b=map(str,pairs[k,"primary"])
        for key,field,u in ((a,"a","ratio"),(b,"b","ratio"),("primary","I","I"),
                            (a,"a_delta","delta_us"),(b,"b_delta","delta_us")):
            lo,hi=bounds[k,s,"joint",key,"always/base",u]
            same(lo,t[field+"_lo"])
            same(hi,t[field+"_hi"])
        assert int(t["a_gain"])==int(endpoint(k,s,a,"always/base",0)=="gain")
        assert int(t["b_loss"])==int(endpoint(k,s,b,"always/base",0)=="loss")
        assert int(t["large_I"])==int(float(t["I_lo"])>1.20)
        assert t["a_same_as_landing"]=="1" and int(t["b_same_as_landing"])==int(k not in {"scx","ggml"})
        assert t["b_wide_code"]!=t["b_control_code"]
        full=all(t[x]=="1" for x in ("a_gain","b_loss","large_I"))
        assert full==(t["conjunction"]=="support")
    print("Reconciled the five original wide branches and 200 comparisons with actual paths")


if __name__=="__main__":
    import sys
    compare(Path(sys.argv[1]) if len(sys.argv)>1 else BASE/"results"/"tables")
