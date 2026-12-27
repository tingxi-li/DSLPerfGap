"""Inspect K2 public weight offsets and the difference from registration order."""
from collections import Counter

from .build import HERE
from .checkpoint_layout import FILES,MODES,PANELS,RECORD,samples
from .design import read
from .graph_report import ROOT,by
from .stats import write_csv


def trigger(a,b):
    """The vector test only applies to naturally aligned FP32 elements."""
    if None in (a,b):
        return "unknown"
    if a%4 or b%4:
        return "subelement"
    assert 0<=a<16 and 0<=b<16
    return "exposed" if a or b else "aligned"


def info():
    log={(v["panel"],v["model"]):v for v in read(FILES)}
    assert len(log)==len(read(FILES))==27
    jobs=list(samples())
    assert len(jobs)==len(log)
    assert Counter(k for k,_,_ in jobs)=={"family":21,"flat":6}
    registry={p:by(read(HERE/(p+"_sites.csv")),("model",)) for p in PANELS}
    for panel,name,f in jobs:
        q=log[panel,name]
        assert (q["sha"],q["size"],q["file"])==(f["sha256"],f["size"],f["file"])
        sites=registry[panel][name,]
        assert len(sites)==int(q["modules"]) and sum(int(s["exposed"]) for s in sites)==int(q["packed"])
        yes=f["file"].endswith(".safetensors")
        assert q["status"]==("inspected" if yes else "other-format")
        if yes:
            assert int(q["tensors"])>=2*len(sites) and 8<int(q["header"])<int(q["size"])
        yield q,sites


def coordinate(q,s,t,tag):
    assert (t["panel"],t["model"],t["name"],t["ordinal"],t["param"])==(
        q["panel"],q["model"],s["name"],s["ordinal"],tag)
    assert t["width"]==t["value_count"]==s["width"] and int(s["width"])%4==0
    assert int(t["packed"])==4*(int(s["gamma" if tag=="weight" else "beta"])%4)
    assert t["shared"] in ("0","1") and t["status"] in ("mapped","transformed","ambiguous")
    for k in ("default","assign"):
        assert 0<=int(t[k])<16
    if t["status"]=="mapped":
        low,high,header=map(int,(t["start"],t["end"],q["header"]))
        assert high-low==4*int(t["width"]) and 0<=low<high<=int(q["size"])-header
        assert int(t["file"])==(header+low)%16 and int(t["payload"])==low%16
        assert t["raw"] and 0<=int(t["source_mod"])<16
        if t["shared"]=="1":
            assert t["source_mod"]==t["assign"]
    else:
        assert not any(t.get(f) for f in ("file","payload","start","end","raw"))
    return t


def observed():
    seq=by(read(RECORD),("panel","model","name","param"))
    for q,sites in info():
        if q["status"]!="inspected":
            continue
        intervals=[]
        for s in sites:
            panel,name=q["panel"],q["model"]
            z=dict(panel=panel,model=name,name=s["name"],width=s["width"],ordinal=s["ordinal"])
            vectors=[]
            for tag in ("weight","bias"):
                t,=seq.pop((panel,name,s["name"],tag))
                v=coordinate(q,s,t,tag)
                vectors.append(v)
                if v["status"]=="mapped":
                    intervals.append((int(v["start"]),int(v["end"])))
            for k in ("packed",*MODES):
                z[k]=trigger(*(int(t[k]) if t.get(k) else None for t in vectors))
            assert z["packed"]==("exposed" if int(s["exposed"]) else "aligned")
            z["shared"]=int(all(v["shared"]=="1" for v in vectors))
            z["same_offset"]=int(all(t.get("source_mod")==t.get("file") and t.get("file") for t in vectors))
            yield z
        loc=sorted(intervals)
        assert all(u[1]<=v[0] for u,v in zip(loc,loc[1:]))
    assert not seq


def compare(g,mode):
    valid={"aligned","exposed"}
    usable=[z for z in g if z[mode] in valid]
    n=Counter(z[mode] for z in g)
    assert sum(n[k] for k in (*valid,"unknown","subelement"))==len(g)
    same=sum(z["packed"]==z[mode] for z in usable)
    other=sum(z["packed"]=="aligned" and z[mode]=="exposed" for z in usable)
    missing=sum(z["packed"]=="exposed" and z[mode]=="aligned" for z in usable)
    assert same+other+missing==len(usable)
    a=sum(z["packed"]=="exposed" for z in usable)
    assert a+other-missing==n["exposed"]
    return dict(mode=mode,sites=len(g),eligible=len(usable),unaligned_element=n["subelement"],
                unknown=n["unknown"],exposed=n["exposed"],registration=a,added=other,missing=missing,
                same_set=int(same==len(g)),same_total=int(a==n["exposed"] and len(usable)==len(g)),
                all_flip=int(len(g)==len(usable) and not same),has_risk=int(n["exposed"]>0),
                shared=sum(t["shared"] for t in g),same_offset=sum(t["same_offset"] for t in g))


def aggregates(items):
    for (panel,mode),z in sorted(by(items,("panel","mode")).items()):
        yield dict(panel=panel,mode=mode,models=len(z),complete=sum(t["sites"]==t["eligible"] for t in z),
                   **{k:sum(t[k] for t in z) for k in z[0] if k not in ("panel","mode","model")})


def main(dest=ROOT):
    obs=list(observed())
    groups=by(obs,("panel","model"))
    comparisons=[dict(panel=k[0],model=k[1],**compare(g,m)) for k,g in sorted(groups.items()) for m in MODES]
    total=list(aggregates(comparisons))
    for name,table in (("sites",obs),("pairs",comparisons),("totals",total)):
        write_csv(dest/("checkpoint_"+name+".csv"),table)
    print("Checkpoints",len(groups),"sites",len(obs))


if __name__=="__main__":
    main()
