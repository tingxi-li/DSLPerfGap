"""N. CPU-only reconstruction of grid, launch, validation and timing records."""
from math import prod
import re

import numpy as np

from .audit import source
from .build import HERE
from .ggml_report import elapsed
from .stats import data,pair,bound
from .suite_build import manifest
from .suite_design import ARMS,PHASES,PLANS,TOP,draw,seed,sequence
from .topk_report import compiled


def binaries(p):
    if p==TOP:
        refs=compiled()
        return {k:refs[k] for k in ("old","new")}
    return manifest()


def check_row(q,x,r):
    assert x["draw"]==draw(q,r)
    assert re.fullmatch("[a-f0-9]{64}",x["digest"])
    if q["pr"]==TOP:
        assert x["shape"]==[q["rows"],q["n"]] and x["target"]==[q["rows"],q["k"]]
    else:
        assert x["shape"]==[q[t] for t in ("z","y","m","n")]
        assert x["target"]==[z//(1+q["view"]) for z in x["shape"]]
    assert x["bytes"]==prod(x["shape"])*(4 if q["pr"]==TOP else 2)


def assess(group,k,p):
    for v in group:
        assert set(v["checks"])==set(ARMS)
        valid=v["intact"] and v["guards"]
        for name,d in v["checks"].items():
            ok=not d["bad"]
            if p==TOP:
                ok=ok and d["range"] and d["unique"]
            else:
                ok=ok and d["reproduce"]
            assert ok==d["valid"]
            valid=valid and ok
            if name=="old":
                assert d["identical"]
            if v["stage"]=="initial":
                assert d["reproduce"]
            yield dict(**k,stage=v["stage"],arm=name,intact=int(v["intact"]),guards=int(v["guards"]),
                       **{name:int(z) if isinstance(z,bool) else z for name,z in d.items()})
        assert v["valid"]==valid


def parse(folder,p,r,records,checks,nodes,smoke=False):
    path=folder/f"{p}-{r}.jsonl.gz"
    raw=data(path)
    assert raw[0]["seed"]==seed(p,r)
    assert all(source(k,h) for k,h in raw[0]["digest"].items())
    for k in ("SUITE.md","suite.py","suite_design.py","suite_grid.csv","suite_rms.cu","suite_inputs.csv"):
        assert source(k,raw[0]["digest"][k])==HERE/k
    assert raw[1]["kind"]=="plan" and raw[1]["smoke"]==smoke and raw[1]["build"]==binaries(p)
    assert raw[-2]["kind"]=="summary" and raw[-2]["total"]==PLANS[p]
    assert all(t["pr"]==p and t["run"]==r for t in raw[1:-1])
    issues=[]
    offsets=[i for i,v in enumerate(raw) if v["kind"]=="case"]+[len(raw)-2]
    assert offsets[0]==2
    for pos,(q,a,b) in enumerate(zip(sequence(p,r),offsets[:-1],offsets[1:],strict=True)):
        g=raw[a:b]
        tag=dict(pr=p,index=q["index"],run=r)
        assert g[0]["params"]==q and g[1]["kind"]=="input" and g[-1]["kind"]=="finish"
        assert all(z["index"]==q["index"] and z["position"]==pos for z in g)
        check_row(q,g[1],r)
        valid=g[-1]["valid"]
        if not valid:
            issues.append(q["index"])
        quality=[v for v in g if v["kind"]=="validation"]
        checks.extend(assess(quality,tag,p))
        assert quality and valid==all(d["valid"] for d in quality)
        timing=[v for v in g if v["kind"]=="time"]
        info=[v for v in g if v["kind"]=="setup"]
        stats=dict(**tag,position=pos,valid=int(valid),timed=int(bool(timing)),digest=g[1]["digest"],
                   draw=g[1]["draw"],bytes=g[1]["bytes"],seconds=g[-1]["elapsed"])
        assert stats["seconds"]>0
        if info:
            meta,=info
            schedule=meta["phases"]
            assert sorted(schedule)==list(PHASES) and set(meta["nodes"])==set(ARMS)
            for arm,h in sorted(meta["nodes"].items()):
                assert h and any(z["kind"]==0 for z in h)
                for i,c in enumerate(h):
                    nodes.append(dict(**tag,arm=arm,node=i,**c))
            assert [c["stage"] for c in quality]==["initial","replay"]+([] if smoke else schedule)
            assert [t["phase"] for t in timing]==([] if smoke else schedule)
            assert len(g)==(6 if smoke else 10)
            stats.update(setup=meta["elapsed"],first=schedule[0])
        else:
            assert not timing and not valid and not quality[-1]["valid"]
            assert [t["stage"] for t in quality] in (["initial"],["initial","replay"])
        records.append(stats)
        if smoke:
            continue
        for phase in PHASES:
            row=dict(**tag,valid=int(valid),phase=phase,seconds=stats["seconds"])
            if timing:
                t,=[v for v in timing if v["phase"]==phase]
                z=elapsed(t)
                ctrl=pair(z["old"],z["aa"])
                row.update(**pair(z["old"],z["new"]),
                           aa=ctrl["ratio"],aa_lo=ctrl["lo"],aa_hi=ctrl["hi"],aa_delta=ctrl["delta"],
                           aa_stable=int(abs(ctrl["delta"])<2 or 1/1.05<=ctrl["ratio"]<=1.05),
                           strict=bound(np.divide(z["new"],z["old"]),PLANS[p]*2*2),
                           setup=meta["elapsed"],bench=t["wall_s"],old_nodes=len(meta["nodes"]["old"]),
                           new_nodes=len(meta["nodes"]["new"]))
            yield row
    assert raw[-2]["wrong"]==issues


def preflight(folder,only=None):
    for p in ([only] if only else PLANS):
        records,checks,nodes=[],[],[]
        assert not list(parse(folder,p,0,records,checks,nodes,True))
        assert len(records)==PLANS[p]
        bad=[x["index"] for x in records if not x["valid"]]
        print(p,len(records),"cases",len(checks),"checks",len(nodes),"nodes",len(bad),"invalid",bad[:20])
        assert not bad and len(checks)==6*PLANS[p]
