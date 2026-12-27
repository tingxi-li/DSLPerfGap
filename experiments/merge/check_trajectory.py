"""Standalone recheck of all 412 Git prefixes and the 64 single/full estimates.

Derive assignments, validate their digests, verify output checks, and repeat
timing reductions without importing the study, NumPy, a model or a GPU stack.
The result is conditional on the recorded tests and launch metadata.
"""
from collections import Counter, defaultdict
import csv
import gzip
from hashlib import sha256
from itertools import product
import json
from math import comb, isclose, isfinite
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
INPUT = HERE/"results"/"gn_prefix"
TABLES = HERE/"results"/"tables"
MODELS = {"resnet":53,"bit":49,"unet":51}
SETTINGS = tuple(("resnet",x,b) for x,b in product((224,288),(1,16)))+(
    ("bit",448,1),("bit",448,4),("unet",32,1),("unet",32,16))
SOURCES = ("git","release")
MODES = {"graph":15,"eager":11}
VERSIONS = ["5057ca8799f2ad2d7e36a1c1440a68f4f037f27b", "dea3a772e18bb2610341f7bd9e7ecb1284bec023"]


def key(t):
    return (t["model"],int(t["size"]),int(t["batch"]))


def load(path):
    with path.open(encoding="utf8") as f:
        return list(csv.DictReader(f))


def bound(x,family=1):
    """Two-sided sign bounds with one interval per member of the family."""
    n=len(x)
    rank=max(k for k in range(n) if 40*family*sum(comb(n,i) for i in range(k))<=2**n)
    assert rank>=1
    y=sorted(x)
    return y[rank-1],y[-rank]


def prefix(i,n):
    return {1:"first",(n+3)//4:"quarter",(n+1)//2:"half",n:"all"}.get(i,f"p{i:02d}")


def deploy(names,mode):
    """Reconstruct every recorded plan in the writer's canonical order."""
    n=len(names)
    plans={"stock":"stock"}
    for s in SOURCES:
        def add(label,positions,override=""):
            changes=set(positions)
            plans[s+"_"+label]={v:(override or s+"_new") if j in changes else s+"_old"
                                for j,v in enumerate(names)}
        for tag,ids in (("old",()),("aa",()),("first",[0]),("rest",range(1,n)),("all",range(n))):
            add(tag,ids)
        if mode=="graph":
            for i in range(2,n):
                tag=prefix(i,n)
                if s=="git" or tag in ("quarter","half"):
                    add(tag,range(i))
            if s=="git":
                add("divisor",[0],"divisor")
                add("constants",[0],"constants")
                add("every",range(n),"constants")
    return plans


def digest(value):
    return sha256(json.dumps(value,separators=(",",":")).encode()).hexdigest()


def passed(t,expected):
    core=t["finite"] and t["strict"] and 0<=t["rel_l2"]<=.0001
    if expected:
        assert t["predictions"]==expected and 0<=t["same_top1"]<=expected
        core &= t["same_top1"]==expected
    assert t["passed"]==core
    return core


def usable(out,arm,n,mode):
    left,right=(out[arm,k] for k in ("before","after"))
    good=mode!="graph" or left["output"]==right["output"]
    for item in (left,right):
        assert len(bytes.fromhex(item["output"]))==32
        for check in ("parent","direct") if mode=="graph" else ("parent",):
            good &= passed(item["tests"][check],n)
        if arm.endswith("_aa"):
            other=arm.removesuffix("aa")+"old"
            good &= item["tests"]["parent"]["exact"] and item["output"]==out[other,item["when"]]["output"]
    return good


def change(arm,baseline):
    return median(100*(a-b)/b for a,b in zip(arm,baseline,strict=True))


def block(event,marks,model,b):
    mode=event["phase"]
    samples=event["samples"]
    arms=set(samples)
    assert event["inner"]==1 and len(event["order"])==MODES[mode]
    assert all(sorted(order)==sorted(arms) for order in event["order"])
    assert all(len(t)==MODES[mode] and all(x>0 and isfinite(x) for x in t) for t in samples.values())
    assert len(marks)==len(arms)*2 and set(marks)==set(product(arms,("before","after")))
    numerical={a:usable(marks,a,b if model!="unet" else 0,mode) for a in arms}
    for s in SOURCES:
        if s+"_old" not in arms:
            continue
        old,copy=s+"_old",s+"_aa"
        drift=change(samples[copy],samples[old])
        positions=range(1,MODELS[model]+1) if (s,mode)==("git","graph") else (1,MODELS[model])
        for i in positions:
            tag=prefix(i,MODELS[model])
            arm=s+"_"+tag
            if arm in arms:
                valid=all(numerical[v] for v in (arm,old,copy))
                yield (s,mode,tag),(valid,drift,change(samples[arm],samples[old]),
                                    change(samples[arm],samples[copy]))


def observe(model,run,inputs):
    with gzip.open(INPUT/f"{model}-{run}.jsonl.gz","rt",encoding="utf8") as f:
        data=[json.loads(line) for line in f]
    assert data[0]["kind"]=="env" and data[-1]["kind"]=="done"
    assert data[1]["versions"]==VERSIONS and data[1]["smoke"] is False
    traces,requests,events,checks,records={},{},{},defaultdict(dict),{}
    for row in data[2:-1]:
        assert (row["model"],row["run"],row["pr"])==(model,run,1112)
        cfg=key(row)
        assert cfg in SETTINGS
        if row["kind"]=="trace":
            assert cfg not in traces
            order=row["order"]
            assert len(order)==len(set(order))==MODELS[model]
            plans={m:deploy(order,m) for m in MODES}
            assert (row["plan"],row["eager"])==(digest(plans["graph"]),digest(plans["eager"]))
            traces[cfg]=plans
        elif row["kind"]=="input":
            slot=cfg,row["request"]
            assert slot+ (row["panel"],) not in records
            anchor=inputs[cfg,run,row["request"]]
            assert row["sources"]==anchor["sources"] and row["content"]==anchor["content"]
            assert len(bytes.fromhex(row["sha"]))==32
            assert row["sha"]==requests.setdefault(slot,row["sha"])
            records[slot+(row["panel"],)]=set(row["modes"])
        elif row["kind"] in ("check","time"):
            slot=cfg,row["request"],row["panel"],row["phase"]
            if row["kind"]=="time":
                assert slot not in events
                events[slot]=row
            else:
                k=row["arm"],row["when"]
                assert k not in checks[slot]
                checks[slot][k]=row
    expected={c for c in SETTINGS if c[0]==model}
    assert traces.keys()==expected and events.keys()==checks.keys()
    assert requests.keys()==set(product(expected,range(11)))
    assert events.keys()=={(*o,m) for o,modes in records.items() for m in modes}
    assert len(events)==sum(11*(4 if model=="resnet" and c[2]==16 else 2) for c in expected)
    units={}
    for cfg,j in requests:
        for mode in MODES:
            group=[q for q in events if q[:2]==(cfg,j) and q[3]==mode]
            split=model=="resnet" and cfg[2]==16 and mode=="graph"
            assert sorted(q[2] for q in group)==([0,1,2] if split else [0])
            seen=Counter(k for q in group for k in events[q]["samples"])
            assert set(seen)==set(traces[cfg][mode])
            assert all(v==(3 if split and k in ("stock","git_old","git_aa") else 1) for k,v in seen.items())
            for q in group:
                for feature,stats in block(events[q],checks[q],model,cfg[2]):
                    slot=cfg,*feature,run,j
                    assert slot not in units
                    units[slot]=stats
    return requests,units


def label(bounds,valid,stable):
    if not valid:
        return "invalid"
    if not stable:
        return "unstable"
    if all(lo>1 for lo,hi in bounds):
        return "loss"
    if all(hi< -1 for lo,hi in bounds):
        return "gain"
    if all(-1<=lo<=hi<=1 for lo,hi in bounds):
        return "bounded"
    return "unresolved"


def result(data,families):
    assert len(data)==33
    clean=all(v[0] for v in data.values())
    def values(run,c):
        return [data[run,i][c] for i in range(11)]
    drift=max(abs(median(values(run,1))) for run in (1,2))
    stable=drift<1
    points=[median(values(r,2)) for r in range(3)]
    obs=dict(screen=points[0],process1=points[1],process2=points[2],pct=sum(points[1:])/2,max_drift=drift)
    sets={"classification":[bound(values(r,c)) for r,c in product((1,2),(2,3))]}
    for name,count in families.items():
        sets[name]=[bound(values(1,c)+values(2,c),count*2) for c in (2,3)]
    for name,ranges in sets.items():
        obs[name]=label(ranges,clean,stable)
        tag="" if name=="classification" else name+"_"
        obs[tag+"lo"]=min(a for a,b in ranges)
        obs[tag+"hi"]=max(b for a,b in ranges)
    return obs


def audit():
    if not __debug__:
        raise RuntimeError("Run without -O")
    inputs={(key(t),int(t["run"]),int(t["request"])):t for t in load(HERE/"gn_prefix_inputs.csv")
            if t["smoke"]=="0"}
    assert len(inputs)==264
    rows=defaultdict(dict)
    drawn=defaultdict(set)
    for name,r in product(MODELS,range(3)):
        requests,times=observe(name,r,inputs)
        for (cfg,_),sha in requests.items():
            drawn[cfg].add(sha)
        for (*item,trial,j),value in times.items():
            assert (trial,j) not in rows[tuple(item)]
            rows[tuple(item)][trial,j]=value
    assert set(drawn)==set(SETTINGS) and all(len(v)==33 for v in drawn.values())
    computed={}
    for item,stats in rows.items():
        cfg,source,mode,tag=item
        families={}
        if (source,mode)==("git","graph"):
            families["curve"]=412
        if tag in ("first","all"):
            families["joint"]=64
        computed[item]=result(stats,families)
    assert len(computed)==412+64-16
    assert sum("curve" in r for r in computed.values())==412
    assert sum("joint" in r for r in computed.values())==64
    # Read the study output only after every independent classification.
    unmatched=set(computed)
    for t in load(TABLES/"gn_prefix_estimates.csv"):
        feature=key(t),t["source"],t["phase"],t["effect"]
        if feature not in computed:
            continue
        unmatched.remove(feature)
        for col,x in computed[feature].items():
            assert x==t[col] if isinstance(x,str) else isclose(x,float(t[col]),abs_tol=1e-10,rel_tol=1e-12),(
                feature,col,x,t[col])
    assert not unmatched
    print("Git and extracted change, 64 first/all checks. Git graphs, all 412 prefixes, 264 inputs.")
    for c in SETTINGS:
        order=[computed[c,"git","graph",prefix(k,MODELS[c[0]])] for k in range(1,1+MODELS[c[0]])]
        print(*c,"first/all %",*(f'{t["pct"]:+.3f}' for t in (order[0],order[-1])),
              "primary",order[0]["classification"],order[-1]["classification"],
              "simultaneous",order[0]["curve"],order[-1]["curve"])


if __name__=="__main__":
    audit()
