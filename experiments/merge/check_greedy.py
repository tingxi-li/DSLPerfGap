"""Read 20 raw forward logs and audit all forecasts without importing project code."""
from collections import Counter,defaultdict
from fractions import Fraction as F
import csv
import gzip
from hashlib import sha256
import json
from math import isclose,prod
from pathlib import Path
from random import Random
from statistics import median

ROOT=Path(__file__).resolve().parent
DATA=ROOT/"results"
MODELS=("tiny","qwen","pythia","smol17","q25_3")
CLOCKS=("synthetic","cold","repeat","tail","producer","split","full")
MODEL=("full","producer","split")
MARGINS=(.5,1,2,5)
STRATEGIES=("unchanged","relative","published","cold","tail")


def load(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def rows(name):
    return load(DATA/"tables"/f"greedy_{name}.csv")


def equal(a,b):
    assert isclose(float(a),float(b),rel_tol=2e-10,abs_tol=2e-10),(a,b)


def identity(t):
    return t["model"],t["context"],int(t["batch"])


def arm(x,ref,target):
    samples=x["samples"]
    assert x["inner"]==1 and all(sorted(s)==["aa","new","old"] for s in x["order"])
    values=[(F(str(a)),F(str(b))) for a,b in zip(samples[ref],samples[target],strict=True)]
    assert len(values)==31 and all(a>0 and b>0 for a,b in values)
    return dict(ratio=sorted(b/a for a,b in values),gap=sorted(b-a for a,b in values),
                before=median(a for a,b in values),after=median(b for a,b in values))


def gather():
    docs=load(ROOT/"warper_documents.csv")
    archive=load(ROOT/"warper_assets.csv")
    src=[q for q in load(ROOT/"light_sources.csv") if q["pr"]=="1676"]
    records={}
    data={}
    count=0
    for key in MODELS:
        used=set()
        for r in range(4):
            path=(ROOT/"attempts/greedy_preflight" if r==3 else DATA/"greedy")/f"{key}-{r}.jsonl.gz"
            with gzip.open(path,"rt") as f:
                trace=[json.loads(line) for line in f]
            count+=1
            assert trace[0]["kind"]=="env" and trace[-1]["kind"]=="done"
            for name,h in trace[0]["digest"].items():
                candidates=[ROOT/name,ROOT.parent/"pilot"/name,*(ROOT/"provenance").glob("*/"+name)]
                assert any(p.is_file() and sha256(p.read_bytes()).hexdigest()==h for p in candidates),name
            assert all(x["hw"]["other"]==0 for x in trace if "hw" in x)
            model=trace[1]
            assert model["upstream"]==src and model["run"]==r and model["smoke"]==(r==3)
            assert [{k:str(v) for k,v in t.items()} for t in model["weights"]]==[y for y in archive if y["model"]==key]
            seed=70918476+10007*MODELS.index(key)+1931*r
            assert trace[0]["seed"]==seed
            order=[(c,b) for c in ("prefill","decode") for b in (1,4,16)]
            Random(seed).shuffle(order)
            selected=[q for q in docs if q["model"]==key and int(q["run"])==r]
            selected.sort(key=lambda t:(int(t["group"])%3,int(t["slot"]),(int(t["group"])//3-r)%3))
            source={q["document"] for q in selected[:16]}
            assert len(source)==16 and used.isdisjoint(source)
            used.update(source)
            failed=[]
            for pos,(c,b) in enumerate(order):
                batch=[t for t in trace if t.get("pos")==pos]
                x=batch[0]
                assert x["kind"]=="case" and x["documents"]==selected[:b]
                assert all(identity(t)==(key,c,b) for t in batch)
                assert x["c"]["prefix"]==(511 if c=="decode" else 0)
                data[key,c,b,r]=x["synthetic"],x["hashes"]["0"]["ids"]
                timer=[t for t in batch if t["kind"]=="time"]
                valid=[t for t in batch if t["kind"]=="check"]
                assert not (r==3 and timer)
                if not batch[-1]["valid"]:
                    assert not r==3
                    failed.append(pos)
                    for mode in CLOCKS:
                        records[key,c,b,mode,r]=None
                    continue
                assert x["initial"] and len(valid)==(5 if r==3 else 10)
                assert all(t["valid"] and t["intact"] for t in valid)
                assert all(j["valid"] and j["ids"] for t in valid for j in t["tests"].values())
                setup,=[t for t in batch if t["kind"]=="setup"]
                assert all(z["rest"]==setup["producer"] and
                           z["model_nodes"]==len(z["kernels"])+setup["producer_nodes"]
                           for z in setup["arms"].values())
                if r<3:
                    assert sorted(t["phase"] for t in timer)==sorted(CLOCKS)
                    segment={t["phase"]:t for t in timer}
                    for name in ("old","aa","new"):
                        streams=[segment[v]["samples"][name] for v in ("producer","tail","split")]
                        assert all(abs(u+v-w)<max(.2,w/1e6) for u,v,w in zip(*streams))
                    for t in timer:
                        records[key,c,b,t["phase"],r]=(arm(t,"old","aa"),arm(t,"old","new"),arm(t,"aa","new"))
            assert trace[-2]["failures"]==failed
            assert all(data[key,"decode",b,r]==data[key,"prefill",b,r] for b in (1,4,16))
    assert count==20 and len(records)==630
    print("Checked",count,"integration logs and",len(data),"document batches")
    return records


def classify(low,high,stable,margin=None):
    if not stable:
        return "unstable"
    small,large=(.99,1.01) if margin is None else (1-margin/100,1+margin/100)
    if margin is None:
        return "loss" if low>1.2 else "gain" if high<10/11 else "unresolved"
    if low>large:
        return "loss"
    if high<small:
        return "gain"
    if small<low and high<large:
        return "bounded"
    return "unresolved"


def cells(records):
    tables={identity(t)+(t["phase"],):t for t in rows("cells")}
    assert len(tables)==210
    valid={}
    for t in rows("process"):
        q=identity(t)+(t["phase"],int(t["run"]))
        value=records[q]
        if value:
            for label,x in zip(("control","old","aa"),value,strict=True):
                equal(t[label+"_ratio"],x["ratio"][15])
                equal(t[label+"_delta"],x["gap"][15])
    for key,t in tables.items():
        raw=[records[key+(r,)] for r in range(3)]
        if not all(raw):
            assert t["label"]=="invalid"
            continue
        ctrls=[x[0] for x in raw[1:]]
        pairs=[u for x in raw[1:] for u in x[1:]]
        m=key[-1] in MODEL
        if m:
            stable=all(abs(float(z["ratio"][15])-1)<.01 for z in ctrls)
        else:
            stable=all(F(20,21)<=z["ratio"][15]<=F(21,20) or abs(z["gap"][15])<2 for z in ctrls)
        assert bool(int(t["stable"]))==stable
        pct=100*(median(u[1]["ratio"][15] for u in raw[1:])-1)
        equal(pct,t["pct"])
        bounds={}
        for prefix,j in (("",10),("joint_",3)):
            a=min(x["ratio"][j] for x in pairs)
            b=max(x["ratio"][-j-1] for x in pairs)
            equal(a,t[prefix+"lo"])
            equal(b,t[prefix+"hi"])
            label=classify(float(a),float(b),stable,1 if m else None)
            assert label==t[prefix+"label"]
            if m:
                for margin in MARGINS:
                    status=classify(float(a),float(b),stable,margin)
                    assert t[prefix+"margin"+str(margin)]==status
                    bounds[prefix,margin]=status
        valid[key]=(pct,bounds)
    print("Rebuilt",len(valid),"comparable intervals of 210")
    return valid


def predictions(records,valid):
    inputs=[t for t in load(ROOT/"light_origins.csv") if t["pr"]=="1676"]
    published=prod(float(x["before_us"])/float(x["after_us"]) for x in inputs)**(1/3)
    checks={}
    for t in rows("matches"):
        ids=identity(t)
        complete=all(ids+(c,) in valid for c in CLOCKS)
        assert bool(int(t["valid"]))==complete
        if not complete:
            continue
        a,b,c=[records[ids+(s,0)][1] for s in ("full","cold","tail")]
        # No treatment time for the integrated graph is read in these five estimates.
        total=a["before"]
        estimates=[0,100*(b["ratio"][15]-1),100*float(b["before"]/total)*(1/published-1),
                   100*b["gap"][15]/total,100*c["gap"][15]/total]
        measured,outcome=valid[ids+("full",)]
        for name,x in zip(STRATEGIES,estimates,strict=True):
            equal(t[name+"_pred"],x)
            for margin in MARGINS:
                p="gain" if x < -margin else "loss" if x > margin else "bounded"
                checks[ids+(name,margin)]=(p,outcome["",margin],outcome["joint_",margin],abs(x-measured))
    ivals=defaultdict(list)
    for t in rows("predictions"):
        k=identity(t)+(t["method"],float(t["margin"]))
        p,a,j,d=checks.pop(k)
        assert (p,a,j)==(t["forecast"],t["actual"],t["joint"])
        equal(t["absolute"],d)
        for context in ("all",t["context"]):
            for mode,v in (("actual",a),("joint",j)):
                ivals[k[-2:]+(context,mode)].append((p,v,float(d)))
    assert not checks
    for t in rows("overview"):
        items=ivals.pop((t["method"],float(t["margin"]),t["context"],t["evidence"]))
        z=[x for x in items if x[1] in ("loss","bounded","gain")]
        assert len(z)==int(t["clear"]) and len(items)==int(t["settings"])
        assert sum(a==b for a,b,d in z)==int(t["correct"])
        equal(t["median_abs"],median(e for _,_,e in items))
        counts=Counter((b,a) for a,b,d in z)
        for a in ("loss","gain","bounded"):
            for b in ("loss","gain","bounded"):
                assert counts[a,b]==int(t[a+"_as_"+b])
    assert not ivals
    print("Checked five first-pass forecasts and four held-out margins")


if __name__=="__main__":
    if not __debug__:
        raise SystemExit("Use Python without -O")
    records=gather()
    predictions(records,cells(records))
