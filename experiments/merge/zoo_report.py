"""J3b. Validate the callback, observed shape histories and paired host timings offline."""
from collections import Counter
from math import comb,prod
from pathlib import Path
from statistics import median
import json

import numpy as np

from .build import HERE,RESULTS
from .design import read
from .graph_report import by,ROOT
from .ort_design import tile
from .rollback_design import geometry
from .rollback_report import libraries
from .stats import bound,pair,write_csv,data
from .zoo_assets import EXTRA,MODELS,PINS,digest
from .zoo_design import (BLOCKS,COPIES,CUSTOM,DTYPE,LOCAL,NAMES,SETTINGS,SITES,arms,
                         choices,graph_key,menu,order,seed)
from .zoo_inputs import REPS,identity
from .zoo_profile_report import validate_trace

SHAPES=("entry","batch","size")
ENDPOINTS=(("old","aa"),("old","new"),("old","fix"),("new","fix"))
TESTS=sum(SITES[i]*len(menu(i)) for i in MODELS)
FAMILY=TESTS*2*2


def percentile(x):
    """Exact empirical bootstrap median percentile limits for odd n requests."""
    a=sorted(x)
    n=len(a)
    assert n%2 and all(np.isfinite(a))
    weights=[sum(comb(n,j)*k**j*(n-k)**(n-j) for j in range(n//2+1,n+1)) for k in range(1,n+1)]
    def value(t):
        return next(v for v,w in zip(a,weights) if 40*w>=t*n**n)
    return dict(ratio=median(a),lo=value(1),hi=value(39))


def options(i,phase):
    if phase!="model":
        return ENDPOINTS
    more=[("old",x) for x in arms(i) if x not in ("old","aa","new","fix","stock")]
    return (*ENDPOINTS,("stock","old"),("stock","fix"),*more)


def bridge_binaries(root):
    prior={x["arm"]:x for x in libraries(root)}
    records=read(root/"zoo_builds.csv")
    assert [x["arm"] for x in records]==[*NAMES,"bridge"]
    for x in records[:-1]:
        t=prior[x["arm"]]
        assert all(x[k]==t[v] for k,v in [("arch","arch"),("original","source"),
                    ("flags","flags"),("revision","sha")])
        assert x["source"]!=x["original"]
    q=records[-1]
    assert q["source"]==q["original"]==digest(HERE/"zoo_bridge.cpp")
    assert q["revision"]==EXTRA["onnxruntime_c_api.h"][1]
    assert len({x["compiled"] for x in records})==4
    return records


def count_paths(i,x):
    original=x["before"]
    altered=x["after"]
    shape=graph_key(i)
    assert (x["batch"],x["size"])==shape
    a=validate_trace(original)
    b=validate_trace(altered)
    selection=x["sites"]
    assert len(original["targets"])==len(altered["targets"])==len(selection)==SITES[i]
    assert len(x["counts"])==len(selection)
    assert all(v["calls"]==1 and v["hist"]==[1,0,0] for v in x["counts"])
    assert a.pop(("CUD","Tile"))==b.pop(("CUD",CUSTOM[DTYPE[i]]))==SITES[i]
    assert len({u["node"] for u in selection})==len(selection)
    needed={z["name"]:z for z in altered["targets"]}
    alt_order=[]
    for k,(node,t) in enumerate(zip(selection,original["targets"],strict=True)):
        assert node["site"]==k and node["name"]==t["name"]
        assert t["op"]=="Tile" and t["ep"]=="CUD"
        assert node["dtype"]==DTYPE[i] and node["replacement"]==CUSTOM[DTYPE[i]]
        after=needed[t["name"]]
        assert after==dict(t,op=node["replacement"])
        alt_order.append(after)
    assert len(x["checks"])==len(original["outputs"])==len(altered["outputs"])
    assert all(v["close"] for v in x["checks"])
    return dict(sites=len(selection),events=original["events"],altered=altered["events"],
                stock_gpu=original["gpu"],alt_gpu=altered["gpu"],same_counts=int(a==b),
                same_plan=int(original["plan"]==altered["plan"]),same_order=int(alt_order==altered["targets"]),
                exact=int(all(v["exact"] for v in x["checks"])),
                max_abs=max(v["max_abs"] for v in x["checks"]))


def metadata(i,b,s,r):
    assert r["width"]==(8 if i==10 else 4) and r["xmod"]==r["ymod"]==0
    v,m=tuple(r["shape"]),tuple(r["repeats"])
    out=tuple(a*k for a,k in zip(v,m,strict=True))
    assert out==tuple(r["out"]) and min(v+m)>0
    if i==10:
        assert v==(1,1,s) and m==(b,s,1)
    elif i==3:
        assert v==(1,1,1) and m==(b,s,1)
    elif i==159:
        assert v==(1,1917,4) and m==(b,1,1)
    else:
        g=out[0]
        assert b==1 and v in ((1,g,1,1),(g,1,1,1)) and out==(g,g,1,1)
        assert s//g in ({16,32} if i==167 else {8,16,32})
    identity_only=v==out
    case=None if identity_only else tile(v,m)
    pred=(dict(vector=0,blocks=0,selected="d2d") if identity_only else geometry(case))
    return dict(dtype=DTYPE[i],width=r["width"],shape=json.dumps(v),repeat=json.dumps(m),
                out=json.dumps(out),n=prod(v),t=prod(out),copies=prod(m),identity=int(identity_only),
                stratum=case["stratum"] if case else "d2d",**pred)


def validate_cmd(p,block):
    table=block["nodes"]
    assert set(table)==set(LOCAL) and table["old"]==table["aa"]
    expected={"old":(p["t"]+255)//256,"new":p["blocks"],"fix":(p["t"]+1023)//1024}
    for impl in NAMES:
        cmd=table[impl]
        if p["identity"]:
            assert cmd==dict(kind=1)
        else:
            assert p["blocks"]<128 and p["selected"]=="output"
            assert cmd["kind"]==cmd["status"]==0 and cmd["block"]==[256,1,1]
            assert cmd["grid"]==[expected[impl],1,1]
            assert "Memcpy" in cmd["kernel"]
            if impl=="fix":
                assert "FromOutput" in cmd["kernel"]


def check_schedule(phase,i,q):
    labels=arms(i) if phase=="model" else LOCAL
    n=BLOCKS if phase=="model" else 31
    assert q["phase"]==phase and q["inner"]==1
    assert len(q["order"])==n and all(sorted(z)==sorted(labels) for z in q["order"])
    assert set(q["samples"])==set(labels) and all(len(v)==n for v in q["samples"].values())
    copies=q.get("copies",1)
    assert q["prep"]==("warm" if phase=="model" else "evict" if copies==1 else None)
    return {name:np.array(v)/copies for name,v in q["samples"].items()}


def parse(path,i,r,artifacts,smoke=False):
    rows=data(path)
    assert rows[0]["seed"]==seed(i,r)
    cfg=rows[1]
    assert cfg["kind"]=="configuration" and cfg["pins"]==dict(x.split("==") for x in PINS.read_text().splitlines())
    assert cfg["settings"]==SETTINGS and cfg["builds"]==artifacts
    assert (cfg["entry"],cfg["run"],cfg["smoke"])==(i,r,smoke)
    assert (cfg["blocks"],cfg["copies"],cfg["warm"])==(BLOCKS,COPIES,3)
    path_info=dict(entry=i,run=r,**count_paths(i,rows[2]))
    assert all(path_info[k] for k in ("same_counts","same_plan","same_order"))
    assert rows[-2]["kind"]=="complete"
    expected=[(b,s,0) for b,s in menu(i)] if smoke else order(i,r)
    assert rows[-2]["settings"]==len(menu(i)) and rows[-2]["requests"]==len(expected)
    trials=by(rows[3:-2],("position",))
    assert list(trials)==[(j,) for j in range(len(expected))]
    seen={}
    checks=[]
    observed=[]
    timings=[]
    for n,(b,s,j) in enumerate(expected):
        g=trials[(n,)]
        assert all((z["entry"],z["run"],z["request"],z["batch"],z["size"])==(i,r,j,b,s) for z in g)
        x,y=g[0],g[-1]
        assert x["kind"]==y["kind"]=="check" and x["scope"]==y["scope"]=="model"
        assert (x["stage"],y["stage"])==("before","after")
        assert x["ids"]==identity(i,r,j,b)
        assert len(x["local_meta"])==len(x["local_inputs"])==SITES[i]
        assert all(len(v)==64 for v in (*x["hashes"].values(),*x["local_inputs"]))
        assert all(z["valid"] for z in g if z["kind"]=="check")
        assert tuple(z["arm"] for z in x["checks"])==LOCAL
        assert sorted(z["arm"] for z in y["checks"])==sorted(arms(i))
        assert all(z["valid"] and z["exact"] and z["close"] for z in x["checks"])
        assert all(z["exact"] for z in y["checks"])
        same=all(v["same"] for v in x["checks"])
        first=(b,s) not in seen
        assert x["first"]==first
        key=dict(entry=i,run=r,batch=b,size=s,request=j)
        checks.append(dict(**key,exact=int(same),valid=1,position=n,sites=SITES[i],first=int(first),
                           outputs=json.dumps(x["output_shape"])))
        metas=[]
        for site,m in enumerate(x["local_meta"]):
            assert m["calls"]==2 and m["last"]==0 and m["hist"]==[2,0,0]
            p=metadata(i,b,s,m)
            node=rows[2]["sites"][site]["name"]
            meta=dict(site=site,node=node,digest=x["local_inputs"][site],**p)
            if first:
                observed.append(dict(**key,**meta))
            metas.append(meta)
        assert seen.setdefault((b,s),metas)==metas
        validated=[v for v in g[1:-1] if v["kind"]=="check"]
        controlled=[v for v in g if v["kind"]=="local"]
        assert len(validated)==5*SITES[i]*first and len(controlled)==2*SITES[i]*first
        if first:
            wanted=["initial",*(f"{step}{count}" for count in (1,COPIES) for step in ("captured","timed"))]
            assert all(z["exact"] and z["intact"] and z["guards"] and z["scope"]=="site" for z in validated)
            assert sorted((z["site"],z["stage"]) for z in validated)==sorted(
                (site,st) for site in range(SITES[i]) for st in wanted)
            assert sorted((z["site"],z["copies"]) for z in controlled)==[
                (k,c) for k in range(SITES[i]) for c in (1,COPIES)]
            for z in controlled:
                validate_cmd(metas[z["site"]],z)
        timed=[v for v in g if v["kind"]=="time"]
        assert len(g)==2+len(validated)+len(controlled)+len(timed)
        if smoke:
            assert not timed
            continue
        assert [(v["site"],v["copies"]) for v in timed[:-1]]==[
            (z["site"],z["copies"]) for z in controlled]
        assert timed[-1]["phase"]=="model"
        for z in timed:
            model=z["phase"]=="model"
            phase="model" if model else "single" if z["copies"]==1 else "repeated"
            k=z.get("site",-1)
            samples=check_schedule("model" if model else "site",i,z)
            if model:
                assert k==-1 and len(z["counts"])==SITES[i]
                for slot,record in enumerate(z["counts"]):
                    pred=Counter(choices(v,SITES[i])[slot] for v in arms(i) if v!="stock")
                    assert record["hist"]==[pred[a]*BLOCKS for a in range(3)]
                    assert record["calls"]==BLOCKS*(len(arms(i))-1)
                    assert all(record[q]==x["local_meta"][slot][q] for q in
                               ("shape","repeats","out","width","xmod","ymod"))
            for left,right in options(i,phase):
                a,u=samples[left],samples[right]
                aa=pair(samples["old"],samples["aa"])
                out=dict(**key,site=k,phase=phase,base=left,arm=right,wall=z["wall_s"],
                         aa=aa["ratio"],aa_delta=aa["delta"],**pair(a,u))
                if not model:
                    out["strict_lo"]=bound(u/a,FAMILY)
                timings.append(out)
    return path_info,checks,observed,timings


def preflight(folder):
    artifacts=bridge_binaries(RESULTS)
    for i in MODELS:
        p,c,obs,_=parse(folder/f"{i}-0.jsonl.gz",i,0,artifacts,True)
        print(i,len(c),len(obs),sum(x["exact"] for x in c),p["same_plan"],p["same_order"])


KEYS=(*SHAPES,"phase","site","base","arm")


def processes(timings):
    for key,cells in by(timings,(*KEYS,"run")).items():
        z=dict(zip((*KEYS,"run"),key))
        if z["phase"]=="model":
            assert len(cells)==REPS and {u["request"] for u in cells}==set(range(REPS))
            z.update(percentile([v["ratio"] for v in cells]))
            delta=percentile([v["delta"] for v in cells])
            z.update(delta=delta["ratio"],delta_lo=delta["lo"],delta_hi=delta["hi"])
        else:
            t,=cells
            z.update({k:t[k] for k in ("ratio","lo","hi","delta","delta_lo","delta_hi","strict_lo")})
        z.update({k:median(o[k] for o in cells) for k in ("aa","aa_delta","old_us","new_us")})
        if z["phase"]=="model":
            z["stable"]=int(abs(z["aa"]-1)<.01)
        else:
            z["stable"]=int(1/1.05<=z["aa"]<=1.05 or abs(z["aa_delta"])<2)
        yield z


def summary(measured):
    for key,group in sorted(by(measured,KEYS).items()):
        z=dict(zip(KEYS,key))
        a,b,c=sorted(group,key=lambda r:r["run"])
        assert [a["run"],b["run"],c["run"]]==[0,1,2]
        lo,hi=min(b["lo"],c["lo"]),max(b["hi"],c["hi"])
        floor=min(b["delta_lo"],c["delta_lo"])
        z.update(lower=lo,upper=hi,delta_lower=floor,delta_upper=max(b["delta_hi"],c["delta_hi"]),
                 stable=min(b["stable"],c["stable"]),aa=max(abs(q["aa"]-1) for q in (b,c)))
        for column in ("ratio","old_us","new_us","delta"):
            z[column]=(b[column]+c[column])/2
            for v in (a,b,c):
                z[column+str(v["run"])]=v[column]
        if z["phase"]=="model":
            z["direction"]=("unstable" if not z["stable"] else "slower" if lo>1.01 else
                            "faster" if hi<.99 else "inside" if lo>=.99 and hi<=1.01 else "unresolved")
        else:
            strict=min(b["strict_lo"],c["strict_lo"])
            z.update(harm=int(lo>1.20),gain=int(hi<1/1.10),strict_lo=strict,
                     robust=int(z["stable"] and lo>1.20 and strict>1.20 and floor>2))
        yield z


def transport(rows):
    for tags,items in sorted(by(rows,SHAPES).items()):
        key=dict(zip(SHAPES,tags))
        i=key["entry"]
        total=SITES[i]
        model={(x["base"],x["arm"]):x for x in items if x["phase"]=="model"}
        local={(x["phase"],x["site"],x["arm"]):x for x in items
               if x["phase"]!="model" and x["base"]=="old"}
        for arm in arms(i):
            if arm in ("old","aa","stock"):
                continue
            t=model["old",arm]
            sites=[u for u,x in enumerate(choices(arm,total)) if x]
            z=dict(**key,arm=arm,total=total,used=len(sites),locations=json.dumps(sites),
                   identity=int(i==159 and key["batch"]==1),direction=t["direction"],
                   stable=t["stable"],old_us=t["old_us"],ratio=t["ratio"],delta=t["delta"],
                   lower=t["lower"],upper=t["upper"])
            for phase in ("single","repeated"):
                sites_used=[local[phase,k,"fix" if arm=="fix" else "new"] for k in sites]
                predicted=sum(v["delta"] for v in sites_used)
                z.update({phase+"_"+k:v for k,v in dict(
                    delta=predicted,ratio=1+predicted/t["old_us"],residual=t["delta"]-predicted,
                    baseline=sum(v["old_us"] for v in sites_used)/t["old_us"],
                    worst=max(v["ratio"] for v in sites_used),
                    harms=sum(v["harm"] for v in sites_used),gains=sum(v["gain"] for v in sites_used),
                    robust=sum(v["robust"] for v in sites_used)).items()})
            yield z


def main(root=RESULTS,dest=ROOT):
    builds=bridge_binaries(root)
    profiles,checks,sites,measurements=[],[],[],[]
    for i in MODELS:
        for r in range(3):
            t,c,s,v=parse(root/"zoo_replay"/f"{i}-{r}.jsonl.gz",i,r,builds)
            profiles.append(t)
            checks.extend(c)
            sites.extend(s)
            measurements.extend(v)
    for key,g in by(sites,(*SHAPES,"site")).items():
        assert len(g)==3
        assert len({(z["digest"],z["node"],z["shape"],z["repeat"]) for z in g})==1
    assert len(sites)==TESTS*3
    assert len(checks)==sum(len(menu(i)) for i in MODELS)*3*REPS
    by_run=list(processes(measurements))
    outcomes=list(summary(by_run))
    transfers=list(transport(outcomes))
    assert len(outcomes)==sum(len(menu(i))*(len(options(i,"model"))+2*SITES[i]*len(ENDPOINTS))
                             for i in MODELS)
    for title,t in (("profiles",profiles),("checks",checks),("sites",sites),("pairs",measurements),
                    ("processes",by_run),("summary",outcomes),("transport",transfers)):
        write_csv(dest/("zoo_"+title+".csv"),t)
    print("Deployments",len(transfers),"checks",len(checks),"all-new",
          Counter(t["direction"] for t in transfers if t["arm"]=="new"))


if __name__=="__main__":
    main()
