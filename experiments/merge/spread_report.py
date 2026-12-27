"""Audit J3d copy interventions without loading CUDA or the model."""
from argparse import ArgumentParser
from pathlib import Path
from statistics import median
import json

import numpy as np

from .build import RESULTS
from .design import read
from .graph_report import ROOT,by
from .spread_design import (CANDIDATES,ENTRY,LOCAL,MENU,MODEL,SLOTS,geometry,order,seed)
from .stats import bound,data,pair,write_csv
from .zoo_assets import PINS
from .zoo_design import BLOCKS,SETTINGS,menu
from .zoo_inputs import REPS,identity
from .zoo_report import bridge_binaries,count_paths,metadata,percentile

NTEST=len(MENU)*(len(LOCAL)-2)*2
GROUP=("phase","batch","size","arm")


def builds(root):
    historical=bridge_binaries(root)
    original=historical[1]
    assert original["arm"]=="new"
    rows=read(root/"spread_builds.csv")
    assert [x["arm"] for x in rows]==list(CANDIDATES)
    assert len({x["source"] for x in rows})==len(rows)
    for x in rows:
        assert x["original"]==original["source"] and x["source"]!=x["original"]
        assert all(x[k]==original[k] for k in ("revision","arch","flags"))
        assert x["compiled"]!=original["compiled"] and len(x["compiled"])==64
    return historical,rows


def validate(s,cmd):
    assert set(cmd)==set(LOCAL) and cmd["merged"]==cmd["aa"]
    for name,z in cmd.items():
        p=geometry(s,name)
        assert z["kind"]==z["status"]==0 and z["block"]==[256,1,1]
        assert z["grid"]==[p["gx"],p["gy"],1] and z["shared"]==0
        symbol=z["kernel"]
        assert "_TileMemcpyKernel" in symbol
        if p["vector"]==1:
            assert "aligned_vector" not in symbol and "IdEE" in symbol
        else:
            assert "aligned_vectorIdLi"+str(p["vector"])+"E" in symbol


def compare(t,b,s,r,j,first):
    model=t["phase"]=="model"
    phase="model" if model else "site"
    labels=MODEL if model else LOCAL
    blocks=BLOCKS if model else 31
    assert t["phase"]==phase and t["inner"]==1
    assert model or first
    assert len(t["order"])==blocks and all(sorted(q)==sorted(labels) for q in t["order"])
    assert t["prep"]==("warm" if model else "evict")
    v={a:np.asarray(h,float) for a,h in t["samples"].items()}
    assert set(v)==set(labels) and all(len(h)==blocks for h in v.values())
    if model:
        rec=t["record"]
        assert rec["calls"]==4*BLOCKS and rec["hist"]==[BLOCKS*2,BLOCKS,BLOCKS]
        metadata(ENTRY,b,s,rec)
    noise=pair(v["merged"],v["aa"])
    for arm in labels[1:]:
        u=pair(v["merged"],v[arm])
        p=geometry(s,arm)
        yield dict(phase=phase,batch=b,size=s,run=r,request=j,arm=arm,**p,
                   blocks=p["gx"]*p["gy"],repeats=b*s,bytes=8*b*s*s,**u,
                   aa=noise["ratio"],aa_delta=noise["delta"],
                   strict_gain="" if model else bound(v["merged"]/v[arm],NTEST))


def parse(path,r,catalog,smoke=False):
    t=data(path)
    assert t[0]["seed"]==seed(r)
    cfg=t[1]
    assert cfg["kind"]=="configuration" and cfg["pins"]==dict(x.split("==") for x in PINS.read_text().splitlines())
    assert (cfg["original"],cfg["controls"])==catalog
    assert (cfg["settings"],cfg["warm"],cfg["slots"])==(SETTINGS,3,SLOTS)
    assert (cfg["run"],cfg["smoke"],cfg["blocks"])==(r,smoke,BLOCKS)
    info=count_paths(ENTRY,t[2])
    assert all(info[k] for k in ("same_plan","same_counts","same_order"))
    tasks=order(r,smoke)
    assert t[-2]["kind"]=="complete" and t[-2]["requests"]==len(tasks) and t[-2]["settings"]==len(MENU)
    groups=by(t[3:-2],("position",))
    assert list(groups)==[(n,) for n in range(len(tasks))]
    checked=[]
    observed=[]
    seen={}
    for k,(b,s,j) in enumerate(tasks):
        items=groups[k,]
        assert all((z["batch"],z["size"],z["run"],z["request"])==(b,s,r,j) for z in items)
        h=items[0]
        assert h["kind"]=="check" and h["valid"] and h["ids"]==identity(ENTRY,r,j,b)
        assert tuple(q["arm"] for q in h["checks"])==MODEL
        assert all(q["exact"] and q["slot"]==SLOTS[q["arm"]] for q in h["checks"])
        a=h["metadata"]
        assert a["calls"]==2 and a["hist"]==[2,0,0] and a["last"]==0
        p=metadata(ENTRY,b,s,a)
        assert p["vector"]==geometry(s,"merged")["vector"] and p["blocks"]==geometry(s,"merged")["gx"]
        first=(b,s) not in seen
        assert first==h["first"] and len(h["local"])==64 and seen.setdefault((b,s),h["local"])==h["local"]
        assert set(h["hashes"])=={"input_ids","encoder_ids","encoded"} and all(len(z)==64 for z in h["hashes"].values())
        checked.append(dict(batch=b,size=s,run=r,request=j,position=k,exact=1,
                            same=int(all(u["same"] for u in h["checks"])),first=int(first),
                            local=h["local"],**h["hashes"]))
        expect=["check"]
        if first:
            expect.extend(["launch",*(() if smoke else ("time",)),"validated"])
            assert items[1]["valid"]
            validate(s,items[1]["cmd"])
        if not smoke:
            expect.append("time")
        expect.append("validated")
        assert [q["kind"] for q in items]==expect
        assert [q["phase"] for q in items if q["kind"]=="time"]==([] if smoke else ["site","model"] if first else ["model"])
        assert [q["scope"] for q in items if q["kind"]=="validated" and q["valid"]]==(["site","model"] if first else ["model"])
        for z in items:
            if z["kind"]=="time":
                observed.extend(compare(z,b,s,r,j,first))
    return checked,observed


def reduce(cells):
    for key,g in by(cells,(*GROUP,"run")).items():
        x=dict(zip((*GROUP,"run"),key))
        is_model=x["phase"]=="model"
        if is_model:
            assert len(g)==REPS and {z["request"] for z in g}==set(range(REPS))
            x.update(percentile([q["ratio"] for q in g]))
            d=percentile([q["delta"] for q in g])
            x.update(delta=d["ratio"],delta_lo=d["lo"],delta_hi=d["hi"])
        else:
            a,=g
            x.update({k:a[k] for k in ("ratio","lo","hi","delta","delta_lo","delta_hi","strict_gain")})
        for k in ("old_us","new_us","aa","aa_delta"):
            x[k]=median(q[k] for q in g)
        x["stable"]=int(abs(x["aa"]-1)<.01 if is_model else
                        1/1.05<=x["aa"]<=1.05 or abs(x["aa_delta"])<2)
        yield x


def results(rows):
    for key,g in sorted(by(rows,GROUP).items()):
        y=dict(zip(GROUP,key))
        a,b,c=sorted(g,key=lambda h:h["run"])
        assert [a["run"],b["run"],c["run"]]==[0,1,2]
        p=geometry(y["size"],y["arm"])
        u=geometry(y["size"],"merged")
        y.update(**p,blocks=p["gx"]*p["gy"],base_vector=u["vector"],base_blocks=u["gx"],
                 repeats=y["batch"]*y["size"],bytes=8*y["batch"]*y["size"]**2,
                 lower=min(b["lo"],c["lo"]),upper=max(b["hi"],c["hi"]),
                 delta_lower=min(b["delta_lo"],c["delta_lo"]),delta_upper=max(b["delta_hi"],c["delta_hi"]),
                 stable=min(b["stable"],c["stable"]),aa=max(abs(v["aa"]-1) for v in (b,c)))
        for k in ("old_us","new_us","ratio","delta"):
            y[k]=(b[k]+c[k])/2
            for i,z in enumerate((a,b,c)):
                y[k+str(i)]=z[k]
        if y["phase"]=="model":
            y["direction"]=("unstable" if not y["stable"] else "faster" if y["upper"]<.99 else
                            "slower" if y["lower"]>1.01 else
                            "inside" if y["lower"]>=.99 and y["upper"]<=1.01 else "unresolved")
        else:
            limit=min(b["strict_gain"],c["strict_gain"])
            y.update(strict_gain=limit,
                     robust=int(y["stable"] and y["upper"]<1/1.10 and limit>1.10 and y["delta_upper"]< -2))
        yield y


def verification(root,checks):
    lookup={(q["run"],q["batch"],q["size"],q["request"]):q for r in range(3)
            for q in data(root/"zoo_replay"/f"{ENTRY}-{r}.jsonl.gz")
            if q["kind"]=="check" and q["scope"]=="model" and q["stage"]=="before"}
    for h in checks:
        key=h["run"],h["batch"],h["size"],h["request"]
        shared=(h["batch"],h["size"]) in menu(ENTRY)
        h["in_replay"]=int(shared)
        if shared:
            z=lookup[key]
            assert z["local_inputs"]==[h["local"]]
            assert all(z["hashes"][k]==h[k] for k in ("encoder_ids","input_ids"))
            h["same_hidden"]=int(z["hashes"]["encoded"]==h["encoded"])


def main(root=RESULTS,dest=ROOT):
    catalog=builds(root)
    checks,measured=[],[]
    for r in range(3):
        q,o=parse(root/"spread"/f"t5-{r}.jsonl.gz",r,catalog)
        checks.extend(q)
        measured.extend(o)
    assert len(checks)==len(MENU)*3*REPS and len(measured)==len(MENU)*3*(len(LOCAL)-1+REPS*(len(MODEL)-1))
    verification(root,checks)
    runs=list(reduce(measured))
    full=list(results(runs))
    assert len(full)==len(MENU)*(len(LOCAL)+len(MODEL)-2)
    by_arm={(x["batch"],x["size"],x["arm"]):x for x in full if x["phase"]=="site"}
    for y in full:
        if y["phase"]=="model":
            x=by_arm[y["batch"],y["size"],y["arm"]]
            y.update(projected_delta=x["delta"],projected_ratio=1+x["delta"]/y["old_us"],residual=y["delta"]-x["delta"])
    for tag,table in (("checks",checks),("pairs",measured),("runs",runs),("summary",full)):
        write_csv(dest/f"spread_{tag}.csv",table)
    print("Spread",len(checks),len(full),sum(x.get("robust",0) for x in full))


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("--smoke",type=Path)
    args=p.parse_args()
    if args.smoke:
        q,_=parse(args.smoke,0,builds(RESULTS),True)
        print("Pass",len(q),sum(z["same"] for z in q))
    else:
        main()
