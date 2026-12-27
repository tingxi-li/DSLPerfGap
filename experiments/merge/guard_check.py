"""K4b. Reconstruct all deployment masks, edited nodes, joins and schedules."""
from collections import Counter
import json
from math import prod
from statistics import median

from experiments.pilot.vision_assets import MODEL,MODEL_REV,MODEL_HASH
from .aten_check import manifest
from .aten_frame import digest
from .build import HERE,RESULTS
from .design import read
from .graph_report import by
from .guard_design import (ARMS,COUNTS,FULL,MODELS,PAIRS,DEPLOY,PHASES,REPS,grid,inputs,
                           order,requests,seed,sites,use)
from .stats import data,pair
from .zoo_report import percentile


def identify(name,launch,expected,symbols):
    assert sum(launch["types"].values())==launch["n"] and len(launch["all"])==len(launch["other"])==64
    if name.startswith("l_") or name=="stock":
        assert not launch["pt"]
        assert launch["lg"]==(0 if name=="stock" else len(expected))
        return
    assert launch["lg"]==0 and len(launch["pt"])==len(expected)
    assert len({v["node"] for v in launch["pt"]})==len(expected)
    for z,site in zip(launch["pt"],expected,strict=True):
        endpoint,bx=use(site,name)
        regular=32 if endpoint=="new" and site["span"]<512 else 512
        assert (z["site"],z["side"],z["bx"])==(site["site"],endpoint,bx)
        assert z["symbol"]==symbols[endpoint] and z["original"]==regular
        assert z["span"]==site["span"] and z["rows"]==site["groups"]*site["batch"]
        assert z["edit"]==int(name in ("reset","pin")) and 0<=z["node"]<launch["n"]


def inspect(tag,meta,expected,symbols,slot):
    assert set(meta)==set(ARMS if slot>=0 else FULL)
    assert meta["aa"]["all"]==meta["old"]["all"]
    assert meta["l_aa"]["all"]==meta["l_old"]["all"]
    for a in ("pin","reset"):
        assert meta["new"]["other"]==meta[a]["other"]
        if all(use(s,a)==use(s,"new") for s in expected):
            assert meta["new"]["all"]==meta[a]["all"]
    for a,t in meta.items():
        identify(a,t,expected,symbols)
        values=[use(v,a) for v in expected]
        count=Counter(k for k,b in values)
        changed=sum(o["original"]!=o["bx"] for o in t["pt"])
        yield dict(**tag,slot=slot,arm=a,sites=len(expected),new=count["new"]+count["l_new"],
                   n=t["n"],old=count["old"]+count["l_old"],symbols=len(t["pt"])+t["lg"],
                   warp=sum(b==32 for k,b in values),changed=changed,digest=t["all"],other=t["other"])


def traces(q,trace):
    expected=sites(q)
    assert trace["kind"]=="trace" and trace["q"]==q
    vals={}
    members={}
    for s,v in zip(expected,trace["plan"],strict=True):
        shape=json.loads(s["shape"])
        assert prod(shape)==s["batch"]*s["groups"]*s["span"]
        assert s["site"]==v["site"] and v["dtype"]=="torch.float32"
        assert len(shape)==len(v["stride"]) and all(k>0 for k in v["stride"])
        key=s["shape"],tuple(v["stride"]),s["eps"],s["groups"],s["focus"],s["pin"],s["control"]
        slot=vals.setdefault(key,len(vals))
        assert v["slot"]==slot
        members.setdefault(slot,[]).append(s)
    assert sorted(trace["slots"])==list(members)
    return expected,members


def numeric(t):
    if t["finite"]:
        assert t["max_abs"]>=0 and t["rel_l2"]>=0
        assert t["exact"]==(t["max_abs"]==0)
    else:
        assert not t["strict"] and not t["exact"]
    rel=t["finite"] and t["rel_l2"]<=1e-4
    accepted=t.get("matches",0)==t.get("n",0)
    return int(t["strict"] and rel and accepted),int(rel and accepted)


def benchmark(t,phase,names,smoke):
    assert not smoke
    assert t["kind"]=="time" and t["phase"]==phase
    assert t["inner"]==(8 if phase=="repeat" else 1)
    assert t["prep"]==(None if phase=="full" else phase)
    assert len(t["order"])==PHASES[phase] and all(sorted(v)==sorted(names) for v in t["order"])
    values=t["samples"]
    assert set(values)==set(names) and all(len(v)==PHASES[phase] and min(v)>0 for v in values.values())
    return values


def quality(tag,t,results):
    assert set(t["checks"])==set(FULL)
    expected=tag["batch"] if tag["model"]!="unet" else 0
    n=t["native"]
    valid,rel=numeric(n)
    assert n["n"]==expected
    flags={}
    for a,v in t["checks"].items():
        old,stock=v["old"],v["stock"]
        assert old["n"]==stock["n"]==expected
        x,y=numeric(old)
        u,w=numeric(stock)
        if a in ("aa","old","l_aa","l_old"):
            assert old["exact"]
        if a=="stock":
            assert stock["exact"]
            x=y=True
        status=dict(valid=int(x and valid),relative=int(y and rel),stock=int(u and valid),
                    rel_stock=int(w and rel))
        flags[a]=status
        results.append(dict(**tag,slot=-1,request=t["request"],arm=a,output="model",
                            **status,native=int(valid),exact=int(old["exact"]),native_abs=n["max_abs"],
                            err=old["max_abs"],l2=old["rel_l2"],l2_stock=stock["rel_l2"],
                            matches=old["matches"],n=old["n"],sha=t["source"]))
    return flags


def op_quality(tag,slot,v,checks):
    groups=v["quality"]
    assert set(groups)==set(ARMS) and len(v["source"])==64
    ok={}
    for a,items in groups.items():
        assert len(items)==3
        ok[a]=True
        for j,c in enumerate(items):
            numeric(c)
            ok[a]&=c["strict"]
            checks.append(dict(**tag,slot=slot,request=-1,arm=a,output=("Y","mean","inv")[j],
                               valid=int(c["strict"]),exact=int(c["exact"]),err=c["max_abs"],
                               l2=c["rel_l2"],sha=v["source"]))
    assert groups["old"]==groups["aa"] and groups["l_old"]==groups["l_aa"]
    return ok


def aa_stats(samples,a,b):
    left="l_" if a.startswith("l_") or b.startswith("l_") else ""
    return pair(samples[left+"old"],samples[left+"aa"])


def local_pairs(tag,slot,phase,samples,ok):
    for a,b in PAIRS:
        aa=aa_stats(samples,a,b)
        valid=ok[a] and ok[b]
        yield dict(**tag,slot=slot,phase=phase,before=a,after=b,aa=aa["ratio"],
                   stable=int(1/1.05<=aa["ratio"]<=1.05 or abs(aa["delta"])<2),
                   valid=int(valid),relative=int(valid),**pair(samples[a],samples[b]))


def full_pairs(tag,runs,stored):
    for a,b in DEPLOY:
        paired=[]
        for j,samples,ok in runs:
            aa=aa_stats(samples,a,b)
            label="stock" if a=="stock" else "valid"
            secondary="rel_stock" if a=="stock" else "relative"
            z=dict(**tag,slot=-1,phase="full",before=a,after=b)
            t=dict(**z,request=j,aa=aa["ratio"],aa_delta=aa["delta"],
                   valid=int(ok[a][label] and ok[b][label]),
                   relative=int(ok[a][secondary] and ok[b][secondary]),
                   **pair(samples[a],samples[b]))
            paired.append(t)
            stored.append(t)
        assert len(paired)==REPS
        aa=median(t["aa"] for t in paired)
        med=percentile([t["ratio"] for t in paired])
        delta=percentile([t["delta"] for t in paired])
        yield dict(**z,aa=aa,stable=int(abs(aa-1)<.01),valid=min(t["valid"] for t in paired),
                   relative=min(t["relative"] for t in paired),**med,
                   delta=delta["ratio"],delta_lo=delta["lo"],delta_hi=delta["hi"],
                   old_us=median(v["old_us"] for v in paired),new_us=median(v["new_us"] for v in paired))


def parse(root,folder,k,r,checks,nodes,slots,records,observations,smoke=False):
    raw=data(folder/f"{k}-{r}.jsonl.gz")
    assert raw[0]["seed"]==seed(k,r)
    for f in ("guard.py","guard_assets.py","guard_design.py","guard_call.py","guard_sites.csv",
              "guard_requests.csv","GUARD.md","GUARD_FOCUS.md","driver_graph.py","joint_block.py"):
        assert raw[0]["digest"][f]==digest((HERE/f).read_bytes())
    cfg=raw[1]
    assert cfg["kind"]=="configuration" and (cfg["model"],cfg["run"],cfg["smoke"])==(k,r,smoke)
    assert cfg["builds"]==manifest(root)[46170]
    assert cfg["hashes"]==data(root/"group"/f"group-{r}.jsonl.gz")[1]["hashes"]
    assert set(cfg["symbols"])=={"old","new"} and len(set(cfg["symbols"].values()))==2
    assert cfg["packages"]["timm"]=="1.0.20" and cfg["packages"]["diffusers"]=="0.35.2"
    if k=="resnet":
        assert cfg["source"]==dict(name=MODEL,sha=MODEL_REV,digest=MODEL_HASH)
    else:
        assert cfg["source"]["files"]==[v for v in read(HERE/"resources.csv") if v["id"]==k]
    ledger=inputs(k,r)
    groups=by(raw[2:-2],("position",))
    assert len(groups)==len(grid(k)) and raw[-2]["kind"]=="complete" and raw[-2]["n"]==len(groups)
    for pos,q in enumerate(order(k,r)):
        items=groups[pos,]
        key=dict(**q,run=r)
        assert all((t["index"],t["model"],t["run"])==(q["index"],k,r) for t in items)
        seq=iter(items)
        trace=next(seq)
        expected,members=traces(q,trace)
        perm=requests(q,r)
        assert trace["request"]==perm[0] and trace["sha"]==ledger[q["index"],perm[0]]["sha"]
        for slot in trace["slots"]:
            local=next(seq)
            assert local["kind"]=="local" and local["slot"]==slot
            source=members[slot]
            s=source[0]
            assert local["site"]==s["site"] and set(local["order"])=={"evict","repeat"}
            sig=trace["plan"][s["site"]]
            slots.append(dict(**key,slot=slot,site=s["site"],name=s["name"],visits=len(source),
                              span=s["span"],shape=s["shape"],stride=json.dumps(sig["stride"]),
                              contiguous=int(sig["contiguous"]),focus=s["focus"],pin=s["pin"],
                              warp=s["warp"],control=s["control"],members=json.dumps([v["site"] for v in source])))
            nodes.extend(inspect(key,local["launch"],[s],cfg["symbols"],slot))
            ok=op_quality(key,slot,local,checks)
            if not smoke:
                for ph in local["order"]:
                    t=next(seq)
                    assert t["slot"]==slot
                    yield from local_pairs(key,slot,ph,benchmark(t,ph,ARMS,smoke),ok)
            done=next(seq)
            assert done["slot"]==slot and done["kind"]=="repeat" and done["ok"]
        setup=next(seq)
        assert setup["kind"]=="model"
        nodes.extend(inspect(key,setup["launch"],expected,cfg["symbols"],-1))
        timed=[]
        for j in perm[:1] if smoke else perm:
            out=next(seq)
            assert out["kind"]=="output" and out["request"]==j
            assert out["source"]==ledger[q["index"],j]["sha"]
            ok=quality(key,out,checks)
            if not smoke:
                t=next(seq)
                assert t["request"]==j
                timed.append((j,benchmark(t,"full",FULL,smoke),ok))
            done=next(seq)
            assert done["request"]==j and done["kind"]=="after" and done["ok"]
        end=next(seq)
        assert end["kind"]=="finish" and not list(seq)
        records.append(dict(**key,slots=len(members),sites=len(expected),active=sum(s["warp"] for s in expected),
                            focus=sum(s["focus"] for s in expected),seconds=end["elapsed"],peak=end["peak"]))
        if not smoke:
            yield from full_pairs(key,timed,observations)
