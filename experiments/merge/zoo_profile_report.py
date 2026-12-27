"""Offline audit of dynamic CPU / CUDA visibility, without any profile timestamps."""
from collections import Counter
import json
from math import prod

from .build import HERE,RESULTS
from .graph_report import ROOT
from .stats import data,write_csv
from .zoo_assets import OPS,index,PANEL,verify,PINS
from .zoo_design import SETTINGS,schedule
from .zoo_inputs import identity


def validate_trace(r):
    counts=Counter()
    for ep,op,n in r["operators"]:
        assert ep in ("CPU","CUD") and isinstance(n,int) and n>=1 and counts[ep,op]==0
        counts[ep,op]=n
    assert sum(counts.values())==r["events"]
    assert sum(v for (ep,key),v in counts.items() if ep=="CUD")==r["gpu"]>0
    target=Counter((x["ep"],x["op"]) for x in r["targets"])
    assert all(v==counts[k] for k,v in target.items())
    assert all(target[k]==n for k,n in counts.items() if k[1] in OPS)
    for t in r["outputs"]:
        assert len(t["digest"])==64 and min(t["shape"],default=0)>=0
    return counts


def scalar(x):
    name,=x
    assert isinstance(x[name],list) and min(x[name],default=0)>0
    return name,x[name]


def record(z):
    x,s=scalar(z["inputs"][0])
    y,t=scalar(z["outputs"][0])
    dtype,n=scalar(z["inputs"][1])
    if z["op"]=="Tile":
        assert x==y and dtype=="int64" and n==[len(s)]
        assert len(s)==len(t) and all(b%a==0 for a,b in zip(s,t))
        rep=[b//a for a,b in zip(s,t)]
        unchanged=int(prod(rep)==1)
        width=""
    else:
        assert z["op"]=="OneHot" and n==[1] and t[:-1]==s
        assert y=="float" and scalar(z["inputs"][2])==("float",[2])
        width=t[-1]
        rep=[]
        unchanged=0
    gpu=z["ep"]=="CUD"
    return dict(node=z["name"],op=z["op"],provider=z["ep"],x=x,shape=json.dumps(s),
                y=y,out=json.dumps(t),control=dtype,depth=width,repeat=json.dumps(rep),
                identity=unchanged,gpu=int(gpu),expansion=int(gpu and not unchanged))


def audit(path,smoke=False):
    frame,census=index(),verify()
    lines=data(path)
    assert lines[0]["seed"]==297650 and lines[1]["settings"]==SETTINGS
    assert lines[1]["pins"]==dict(x.split("==") for x in PINS.read_text().splitlines())
    assert lines[1]["smoke"]==smoke and lines[-2]["kind"]=="complete"
    calls,exposure,failed=[],[],[]
    baseline={}
    for j,((i,b,s,mode),r) in enumerate(zip(schedule(),lines[2:-2],strict=True)):
        assert r["index"]==j and (r["entry"],r["batch"],r["size"],r["mode"])==(i,b,s,mode)
        info=frame[i]
        c=census[i]
        stat=sum(int(c[k]) for k in OPS)
        common=dict(index=j,entry=i,model=info["name"],opset=info["opset"],batch=b,size=s,mode=mode)
        entry=dict(**common,static=stat,ok=int(r["kind"]=="check"))
        exposure.append(entry)
        if not entry["ok"]:
            assert r["kind"]=="failed" and r["error"]
            entry["error"]=r["error"]
            failed.append(j)
            continue
        assert r["ids"]==identity(i,0,0,b)
        assert all(len(v)==64 for v in r["hashes"].values())
        actual=Counter(x[2] for x in r["nodes"])
        assert len(r["nodes"])==stat and all(actual[k]==int(c[k]) for k in OPS)
        assert len({(k,n) for _,n,k in r["nodes"]})==stat
        validate_trace(r)
        observed=[]
        origin={(k,n):p for p,n,k in r["nodes"]}
        for site,z in enumerate(r["targets"]):
            node=record(z)
            assert (node["op"],node["node"]) in origin
            observed.append(dict(**common,site=site,source=origin[node["op"],node["node"]],**node))
        calls.extend(observed)
        assert len({x["source"] for x in observed})==len(observed)
        checks=r["checks"]
        if mode=="stock":
            assert not checks and r["valid"]
            if b==1:
                baseline[i]=r
        else:
            old=baseline[i]
            assert old["hashes"]==r["hashes"] and len(checks)==len(r["outputs"])==len(old["outputs"])
            for v,u,w in zip(r["outputs"],old["outputs"],checks,strict=True):
                assert v["shape"]==u["shape"] and v["dtype"]==u["dtype"]
                assert not (v["digest"]==u["digest"]) or w["exact"]
                assert w["exact"]==(w["max_abs"]==0)
                assert not w["exact"] or w["close"]
            assert r["valid"]==all(w["close"] for w in checks)
        entry.update(events=r["events"],gpu_calls=r["gpu"],live=len(observed),
                     absent=stat-len(observed),cpu=sum(x["provider"]=="CPU" for x in observed),
                     cuda=sum(x["gpu"] for x in observed),same=sum(x["identity"] for x in observed),
                     expansion=sum(x["expansion"] for x in observed),
                     exact=int(all(x["exact"] for x in checks)) if checks else "",
                     max_abs=max((x["max_abs"] for x in checks),default=""),
                     passed=int(r["valid"]))
    assert lines[-2]["failures"]==failed
    return exposure,calls


def main(root=RESULTS,dest=ROOT):
    exposure,calls=audit(root/"zoo_profile/profile.jsonl.gz")
    for stem,table in (("visibility",exposure),("calls",calls)):
        write_csv(dest/f"zoo_{stem}.csv",table)
    sample=[x for x in exposure if x["mode"]=="stock" and x["batch"]==1]
    assert tuple(x["entry"] for x in sample)==PANEL
    print("Structural trials",len(exposure),"failed",sum(not x["ok"] for x in exposure))
    print({k:sum(x.get(k,0) for x in sample) for k in
           ("static","live","cpu","cuda","same","expansion")})


if __name__=="__main__":
    main()
