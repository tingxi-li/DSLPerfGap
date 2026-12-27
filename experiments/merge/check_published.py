"""Independently audit CoaT graph execution and the eight-change linkage.

Use python3 -I -S experiments/merge/check_published.py. For the other
consumer studies this checks the join to their original decision tables.
"""
from collections import defaultdict,Counter
from fractions import Fraction as F
import csv
import gzip
import json
from math import comb,isclose
from pathlib import Path
from statistics import median

ROOT=Path(__file__).resolve().parent
RAW=ROOT/"results"
T=RAW/"tables"
ARMS=("old","aa","new","first","rest","twin","x4")
A="together"
B="split"
PANEL={11053,46170,122970,40941,45312,72225,78409,38602}


def rows(name,folder=T):
    with (folder/(name+".csv")).open(newline="",encoding="utf-8") as f:
        return list(csv.DictReader(f))


def close(x,y):
    assert isclose(float(x),float(y),abs_tol=1e-10,rel_tol=1e-10),(x,y)


def graph(nodes):
    return Counter(json.dumps(z,sort_keys=True) for z in nodes)


def check_graph(sub,model,n):
    capture={(t["layout"],t["arm"]):t for t in sub if t["kind"]=="graph"}
    kernels={t["site"]:t for t in sub if t["kind"]=="isolated" and t["phase"]=="bare"}
    assert len(capture)==14 and sorted(kernels)==list(range(n))
    for mode in (A,B):
        common=None
        for arm in ARMS:
            entry=capture[mode,arm]
            found=graph(entry["nodes"])
            targets=Counter()
            for i in range(n):
                chosen=arm
                if arm in ("first","rest"):
                    chosen="new" if (i==0)==(arm=="first") else "old"
                bare=kernels[i]["nodes"][mode+"-"+chosen]
                targets.update(graph(bare))
                if chosen not in ("old","aa"):
                    op,=[u for u in bare if u["kind"]==0]
                    assert "NormalSoftmaxForward" in op["kernel"]
                    t=kernels[i]["cfg"][mode]
                    w=t["inner"]
                    x=min(1<<(w-1).bit_length(),32)
                    y=min(1<<(t["n"]-1).bit_length(),1024//x)
                    if chosen=="x4":
                        x=4
                    assert w%x==0 and op["block"]==[x,y,1]
            assert targets<=found and sum(targets.values())==entry["target"]
            extra=found-targets
            if common is None:
                common=extra
            assert common==extra and sum(extra.values())==entry["non_target"]


def classify(data):
    assert len(data)==2
    combined=sorted(data[0]+data[1])
    assert len(combined)==18
    return min(sorted(v)[1] for v in data),max(sorted(v)[7] for v in data),combined[1],combined[-2]


def verdict(low,high,stable,valid):
    if not valid:
        return "invalid"
    if not stable:
        return "unstable"
    if low>F(101,100):
        return "loss"
    if high<F(99,100):
        return "gain"
    if low>F(99,100) and high<F(101,100):
        return "bounded"
    return "unresolved"


def reassess(model,batch,dtype,streams,results):
    checks={}
    ratios={}
    for r,records in enumerate(streams):
        logits=[t for t in records if t["kind"]=="logits"]
        assert len(logits)==18
        for t in logits:
            assert t["outputs"]["new"]==t["outputs"]["twin"]==t["outputs"]["x4"]
            assert t["outputs"]["old"]==t["outputs"]["aa"]
            for side in ARMS:
                old=t["parent"][side]
                ok=old["finite"] and old["top"] and old["rel_l2"]<=.005
                checks[r,t["request"],t["layout"],side]=ok and t["quality"][side]["valid"]
        for row in records:
            if row["kind"]!="time" or row["phase"]!="model":
                continue
            assert row["prep"] is None and row["inner"]==1
            assert len(row["order"])==21 and all(sorted(v)==sorted(row["samples"]) for v in row["order"])
            v={k:[int(round(z*1e6)) for z in seq] for k,seq in row["samples"].items()}
            assert len(v)==14 and all(len(q)==21 and min(q)>0 for q in v.values())
            for mode in (A,B,"interaction"):
                for side in ("new","aa","first","rest","twin","x4","host","geometry"):
                    if side=="aa" and mode=="interaction":
                        continue
                    arm={"host":"twin","geometry":"x4"}.get(side,side)
                    base={"host":("new",),"geometry":("twin",),"aa":("old",)}.get(side,("old","aa"))
                    for ref in base:
                        def values(layout):
                            return [F(m,n) for m,n in zip(v[layout+"-"+arm],v[layout+"-"+ref],strict=True)]
                        rates=values(mode) if mode!="interaction" else [
                            a/b for a,b in zip(values(A),values(B),strict=True)]
                        ratios[r,row["request"],mode,side,ref]=median(rates)
    for mode in (A,B,"interaction"):
        layouts=(mode,) if mode!="interaction" else (A,B)
        stable=all(F(100,101)<=median(ratios[r,i,m,"aa","old"] for i in range(9))<=F(101,100)
                   for m in layouts for r in (1,2))
        for side in ("new","first","rest","twin","x4","host","geometry"):
            base={"host":("new",),"geometry":("twin",)}.get(side,("old","aa"))
            arm={"host":"twin","geometry":"x4"}.get(side,side)
            valid=all(checks[r,i,m,k] for r in range(3) for i in range(9)
                      for m in layouts for k in ("old","aa",arm,*base))
            points=[classify([[ratios[r,i,mode,side,b] for i in range(9)] for r in (1,2)]) for b in base]
            lo=min(x[0] for x in points)
            hi=max(x[1] for x in points)
            official=results.pop((model,batch,dtype,mode,side))
            assert official["label"]==verdict(lo,hi,stable,valid)
            for k,q in (("lo",lo),("hi",hi),("stable",stable),("valid",valid)):
                close(official[k],q)
            for r in range(3):
                close(official[f"ratio{r}"],median(ratios[r,i,mode,side,base[0]] for i in range(9)))
            if side=="new":
                lower=min(x[2] for x in points)
                upper=max(x[3] for x in points)
                close(official["lower"],lower)
                close(official["upper"],upper)
                assert official["joint"]==verdict(lower,upper,stable,valid)


def check_coat():
    assert 20*240*sum(comb(18,i) for i in range(2))<=2**18<20*240*sum(comb(18,i) for i in range(3))
    ledger=rows("coat_sites",ROOT)
    all_sites=Counter(v["model"] for v in ledger)
    remove={x["model"] for x in ledger if not int(x["full"])}
    models=set(all_sites)-remove
    assert len(models)==5 and len(remove)==3 and sum(all_sites[k] for k in models)==86
    official={(x["model"],int(x["batch"]),x["dtype"],x["layout"],x["contrast"]):x
              for x in rows("coat_models")}
    assert len(official)==420
    weights={r["key"]:r for r in rows("coat_weights",ROOT)}
    for model in sorted(models):
        groups=defaultdict(list)
        for r in range(3):
            with gzip.open(RAW/"coat"/f"{model}-{r}.jsonl.gz","rt") as f:
                log=[json.loads(s) for s in f]
            assert log[0]["kind"]=="env" and log[-1]["kind"]=="done"
            assert log[1]["weights"]==weights[model] and not log[1]["smoke"]
            assert not any(v["hw"]["other"] for v in log if "hw" in v)
            local=defaultdict(list)
            for x in log[2:-2]:
                assert (x["model"],x["run"],x["pr"])==(model,r,38602)
                local[x["batch"],x["dtype"]].append(x)
            assert len(local)==4
            for key,part in local.items():
                assert part[-1]["kind"]=="end"
                check_graph(part,model,all_sites[model])
                groups[key].append(part)
        for (batch,dtype),records in groups.items():
            reassess(model,batch,dtype,records,official)
    assert not official
    print("Verified 15 CoaT measurements and 420 model comparisons")



def chain():
    frame={int(q["pr"]):q for q in rows("augment_panels")}
    assert len(frame)==17 and {p for p,v in frame.items() if int(v["harm"])}==PANEL
    panel={int(q["pr"]):q for q in rows("published_models")}
    assert set(panel)==set(frame)
    for p,t in frame.items():
        u=panel[p]
        assert u["url"]==t["url"] and u["sample"]==t["sample"]
        assert u["public"]==t["panel"] and u["loss_inputs"]==t["losses"]
        assert int(u["selected"])==(p in PANEL)
        close(u["speed"],t["speed0"])
    links={}
    def record(p,m,k,v):
        key=p,m,k
        assert key not in links
        links[key]={"inside":"bounded","slower":"loss","faster":"gain"}.get(v,v)
    for x in rows("deployment_warning_settings"):
        p=int(x["pr"])
        if x["rule"]=="primary" and p in PANEL:
            assert x["url"]==frame[p]["url"] and x["model_source"]=="git"
            record(p,x["model"],x["key"],x["label"])
    for x in rows("warper_effects"):
        if x["arm"]=="new" and x["base"]=="old":
            k="{context} batch={batch} prefix={prefix} k={k}".format_map(x)
            record(int(x["pr"]),x["model"],k,x["margin1"])
    for x in rows("bias_full_summary"):
        if x["arm"]=="new" and x["base"]=="old" and x["cache"]=="0":
            record(72225,x["model"],"{dtype} batch={batch}".format_map(x),x["label1"])
    for x in rows("coat_models"):
        if x["layout"]==A and x["contrast"]=="new":
            record(38602,x["model"],"{dtype} batch={batch} together".format_map(x),x["label"])
    assert len(links)==552 and {p for p,m,k in links}==PANEL
    for p in sorted(PANEL):
        tallies=Counter(label for (q,_,_),label in links.items() if p==q)
        result=panel[p]
        for flag in ("loss","gain","bounded","unresolved","unstable","invalid"):
            close(tallies[flag],result[flag])
        assert sum(tallies.values())==int(result["settings"])
        close(result["eligible"],sum(tallies.values())-tallies["invalid"]-tallies["unstable"])
    for row in rows("published_deployments"):
        assert links.pop((int(row["pr"]),row["model"],row["setting"]))==row["status"]
    assert not links
    print("Verified links between all 17 public admissions and the 552 outcomes for eight selected changes")


if __name__=="__main__":
    if not __debug__:
        raise SystemExit("Run without -O")
    check_coat()
    chain()
