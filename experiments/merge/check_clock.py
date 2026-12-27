"""Recompute the NF4 execution-by-clock contrasts without third-party packages."""
import csv
import gzip
from hashlib import sha256
from itertools import product
import json
from math import comb,isclose,isfinite
from pathlib import Path
from statistics import median

ROOT=Path(__file__).resolve().parent
DATA=ROOT/"results"
TABLES=DATA/"tables"
SYSTEMS={1746:("tiny","qwen"),1949:("tiny","qwen","q3","smol17")}
SHAPES=(1,4,16,128)
ARMS=("old","aa","new")
PAIR=ARMS[:2]
MODES=("graph","eager")
ORDER=set(product(("free","lead"),MODES,ARMS))


def table(path):
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def equal(a,b):
    assert isclose(float(a),float(b),abs_tol=1e-12,rel_tol=1e-12),(a,b)


def load(path):
    with gzip.open(path,"rt") as f:
        rows=list(map(json.loads,f))
    assert rows[0]["kind"]=="env" and rows[-1]["kind"]=="done"
    assert all(not v["hw"]["other"] for v in rows if "hw" in v)
    return rows


def recheck(p,m,h,logs,labels):
    stat=[]
    good=[]
    top=[]
    exact=[]
    queued={key:0 for key in product(MODES,ARMS)}
    for run,l in enumerate(logs):
        v=[r for r in l if r.get("shape")==h and r["kind"]=="validation"]
        blocks=[r for r in l if r.get("shape")==h and r["kind"]=="block"]
        assert len(v)==12 and len(blocks)==60
        for i,item in enumerate(v):
            assert item["request"]==i and item["predictions"]==(1 if h==128 else h)
            assert labels[run,i]==l[1]["ids"][i]
            ok=item["duplicate"]["exact"] and item["pair"]["finite"]
            for q in item["local"]:
                ok=ok and all(q[k]["finite"] and q[k]["rel_l2"]<=.005 for k in ("pair","old","new"))
                if p==1746:
                    ok=ok and q["pair"]["exact"]
            if p==1746:
                ok=ok and item["pair"]["exact"]
            else:
                ok=ok and item["pair"]["finite"] and item["pair"]["rel_l2"]<=.02
            top.append(item["same_top1"]==item["predictions"])
            exact.append(item["pair"]["exact"])
            collected={}
            for j,row in enumerate(blocks[5*i:5*i+5]):
                assert row["block"]==j and row["request"]==i
                parts={tuple(k):value for k,value in zip(row["order"],row["samples"],strict=True)}
                assert set(parts)==ORDER and len(row["samples"])==12
                for (delay,mode,arm),a in parts.items():
                    ok=ok and a["exact"]
                    assert all(isfinite(a[t]) and a[t]>0 for t in ("wall","event","submit"))
                    if delay=="lead":
                        queued[mode,arm]+=int(a["pending"])
                for a,b in (("new","old"),("new","aa"),("aa","old")):
                    def ratio(delay,call,key):
                        left=parts[delay,call,a]
                        right=parts[delay,call,b]
                        return left[key]/right[key]
                    current={"eager_submit":ratio("free","eager","submit")}
                    for mode in MODES:
                        for key in ("wall","event"):
                            current[mode+"_"+key]=ratio("free",mode,key)
                        current[mode+"_lead"]=ratio("lead",mode,"event")
                        current[mode+"_shift"]=current[mode+"_lead"]/current[mode+"_event"]
                    for key in ("wall","event","lead"):
                        current["between_"+key]=current["eager_"+key]/current["graph_"+key]
                    for key,value in current.items():
                        collected.setdefault((key,a,b),[]).append(value)
            stat.append({k:median(x) for k,x in collected.items()})
            good.append(bool(ok))
    return stat,good,top,exact,queued


def guard(x):
    return [median(x[k:k+12]) for k in range(0,36,12)]


def classify(lo,hi,accept,eps):
    if not accept:
        return "invalid"
    if lo>1+eps:
        return "loss"
    if hi<1-eps:
        return "gain"
    return "within" if hi<1+eps and lo>1-eps else "open"


def compare(key,report,stat,accept,top,rank):
    components=[key]
    if key.startswith("between"):
        components=[m+key[len("between"):] for m in MODES]
    if key.endswith("shift"):
        components=[key.split("_")[0]+"_"+m for m in ("event","lead")]
    d=max(abs(x-1) for k in components for x in guard([s[k,"aa","old"] for s in stat]))
    bounds=[]
    for parent in PAIR:
        ratios=[s[key,"new",parent] for s in stat]
        q=sorted(ratios)
        bounds.extend([q[rank-1],q[-rank],*guard(ratios)])
        equal(median(q),report["vs_"+parent])
        for r,x in enumerate(guard(ratios)):
            equal(x,report["vs_"+parent+str(r)])
    a,b=min(bounds),max(bounds)
    equal(a,report["lo"])
    equal(b,report["hi"])
    equal(d,report["max_aa"])
    assert int(report["valid"])==int(accept) and int(report["rank"])==rank
    for k,eps in (("status",.01),("margin2",.02),("margin5",.05),("relaxed",.01),("matched",.01)):
        threshold=.03 if key=="eager_submit" else (.02 if k=="relaxed" else .01)
        assert report[k]==classify(a,b,accept and d<threshold and (top or k!="matched"),eps)
    return report["status"]


def run():
    labels={(int(t["run"]),int(t["request"])):t for t in table(ROOT/"clock_documents.csv")}
    assert len(labels)==37 and len(set(t["sha256"] for t in labels.values()))==37
    def index(t):
        return int(t["pr"]),t["model"],int(t["shape"])
    report={(*index(t),t["metric"]):t for t in table(TABLES/"clock_effects.csv")}
    summary={index(t):t for t in table(TABLES/"clock_matched.csv")}
    endpoints=2*2*12*24
    rank=max(k for k in range(1,19) if 20*endpoints*sum(comb(36,j) for j in range(k))<=2**36)
    assert rank==7 and len(report)==288 and len(summary)==24
    totals={1746:0,1949:0}
    for p in SYSTEMS:
        for m in SYSTEMS[p]:
            initial=load(DATA/"bnb_scope"/f"{p}-{m}-0.jsonl.gz")
            logs=[load(DATA/"forward_clock"/f"{p}-{m}-{r}.jsonl.gz") for r in range(3)]
            for r,l in enumerate(logs):
                assert l[1]["cycles"]==66825000 and not l[1]["smoke"]
                assert l[1]["pr"]==p and l[1]["model"]==m and l[1]["run"]==r
                assert l[1]["libraries"]==initial[1]["libraries"]
                assert l[1]["weights"]==initial[1]["metadata"]
                assert all(l[0][k]==initial[0][k] for k in ("packages","driver","cuda","nvcc","gpu"))
                for name in ("clock_documents.csv","forward_clock.py","clock_design.py","FORWARD_CLOCK.md"):
                    options=[ROOT/name,*(ROOT/"provenance").glob("*/"+name)]
                    assert any(sha256(f.read_bytes()).hexdigest()==l[0]["digest"][name] for f in options)
            for h in SHAPES:
                stat,good,top,exact,queued=recheck(p,m,h,logs,labels)
                y=summary[p,m,h]
                assert (int(y["valid"]),int(y["exact"]))==(sum(good),sum(exact))
                assert all(int(y[c+"_"+a])==q for (c,a),q in queued.items())
                keys={k for k,a,b in stat[0]}
                assert len(keys)==12
                states={k:compare(k,report[p,m,h,k],stat,all(good),all(top),rank) for k in keys}
                for method in ("wall","event","lead"):
                    opposite=states["graph_"+method]=="loss" and states["eager_"+method]=="gain"
                    assert opposite==(y[method]=="loss_gain")
                    if method=="wall":
                        totals[p]+=int(opposite)
    print("Verified",24,"settings,",288,"contrasts,",24*36*5*12,"calls. Graph loss, eager gain",totals)


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Run without -O")
    run()
