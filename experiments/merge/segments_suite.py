"""Independently check the reduction launch plan and preflight before timing."""
from argparse import ArgumentParser
from itertools import groupby
from pathlib import Path
import re
import subprocess
import sys

import numpy as np

from .audit import source
from .bags_design import lengths,verify as bags
from .bags_graphs import describe
from .bags_suite import now
from .design import read
from .framework_check import signature
from .light_decisions import enough
from .segments_build import check
from .segments_design import (DRY,INFO,PHASES,ROOT,arms,order,phases,route,schedule,seed,sizes,verify)
from .segments_source import PR,ORIGIN,digest
from .stats import data,flatten_hw

UPSTREAM={
    "i32":("3fe4a587875ff2d6cd3afd4f5212d05fb41e6e1e6633033c05deb0037339a1a1",
           "bad9990beb3a7acb49bc61fa80820408c8f4f4b634dea9a4f5ccdc28a0d45f5b"),
    "i64":("cea4efe2f01b910012d9cf2f8c6d6e95a608572ea4f55af5d83ac87da9d09a51",
           "c434360afee23398561279e87e6eb1261a90cb99795cbdd8c9f471f0be338e47")}


def inputs(x,g,pairs,r,frame,lists):
    assert x["kind"]=="inputs"
    assert len(set(x["addresses"]))==2 and all(n%128==0 for n in x["addresses"])
    assert x["capacity"]==[max(t["segments"]+1 for t in g),max(t["values"] for t in g)]
    meta={int(k):v for k,v in x["items"].items()}
    assert list(meta)==[t["index"] for t in g]
    for t in g:
        v=meta[t["index"]]
        assert v["bags"]==t["segments"] and v["used"]*t["batch"]==t["values"]
        for k in ("offsets","data","result","canonical","lengths","histogram"):
            assert re.fullmatch("[0-9a-f]{64}",v[k])
        if t["family"]=="test":
            assert (v["data"],v["result"])==UPSTREAM[t["dtype"]]
        if t["family"]=="lists":
            b=frame[t["origin"]]
            ref,=[a for a in lists if (a["graph"],a["orientation"],a["order"],int(a["run"]))==
                  (b["graph"],b["orientation"],b["policy"],r)]
            assert v["source"]==ref["flat"] and v["retained"]==t["segments"]
            assert all(str(v[k])==ref[k] for k in ("lengths","histogram","empty","peak","active","maxima"))
        else:
            n=lengths(frame[t["origin"]],r) if t["origin"]>=0 else sizes(t)
            assert v["source"] is None and v["retained"]==int((n!=0).sum())
            assert all(v[k]==q for k,q in describe(n).items())
            off=np.concatenate(([0],np.cumsum(n))).astype("<i"+str(t["bits"]//8))
            assert v["offsets"]==digest(off.tobytes())
        assert v["bound"]==v["peak"]*t["batch"]*(1000 if t["family"]=="test" else 8)
        assert v["bound"] < (2**24 if t["dtype"]=="f32" else 2**31)
    for e in pairs:
        if e["group"]!=g[0]["group"]:
            continue
        a,b=meta[e["source"]],meta[e["target"]]
        if e["category"] in ("empty","placebo","imbalance","skew","histogram"):
            assert a["data"]==b["data"]
        if e["category"] in ("empty","placebo","histogram","order"):
            assert a["canonical"]==b["canonical"]
        if e["category"] in ("histogram","order"):
            assert a["histogram"]==b["histogram"]


def graphs(x,g):
    assert x["kind"]=="setup"
    graphs={(q["segments"],q["values"],q["arm"]):q["trace"] for q in x["graphs"]}
    expected={(t["segments"],t["values"],a) for t in g for a in arms(t,"write")}
    assert len(graphs)==len(x["graphs"]) and set(graphs)==expected
    for (m,n,a),seq in graphs.items():
        t=next(t for t in g if (t["segments"],t["values"])==(m,n))
        y=route(t,a)
        v={"f32":"f","i32":"i","i64":"l"}[t["dtype"]]
        j="i" if t["bits"]==32 else "l"
        k,=[w for w in seq if "_segment_sum_csr_cuda_kernel" in w.get("kernel","")]
        assert k["kind"]==k["status"]==0 and "kernelI"+v+j+"EE" in k["kernel"]
        assert k["grid"]==[m,y,1] and k["block"]==[256,1,1]
        assert len(seq)==1+int(y>1)
        if y>1:
            z,=[w for w in seq if w is not k]
            assert z["kind"]==2 or (z["kind"]==z["status"]==0 and "fill" in z["kernel"].lower())
        if a=="aa":
            assert signature(seq,True)==signature(graphs[m,n,"old"],True)
        if a=="new" and y in (1,2) and (m,n,"one") in graphs:
            assert signature(seq,True)==signature(graphs[m,n,"one" if y==1 else "two"],True)


def checks(x,g,where):
    assert x["kind"]=="check" and x["stage"]==where
    actual={(k["index"],k["mode"],k["arm"]) for k in x["checks"]}
    expected={(t["index"],s,a) for t in g for s in (("graph","sync") if t["sync"] else ("graph",))
              for a in arms(t,s)}
    assert actual==expected and len(actual)==len(x["checks"])
    assert x["valid"]==all(k["exact"] and k["untouched"] and k["guards"] for k in x["checks"])
    return x["valid"]


def checked(folder,r,root=None):
    raw=data(folder/f"{PR}-{r}.jsonl.gz")
    assert raw[0]["seed"]==seed(r) and all(source(k,v) for k,v in raw[0]["digest"].items())
    assert all(t["other"]==0 for t in flatten_hw(raw))
    assert raw[-2]["kind"]=="complete" and raw[-1]["allocated"]>0
    assert all((x["pr"],x["run"])==(PR,r) for x in raw[1:-1])
    cfg=raw[1]
    assert cfg["kind"]=="config" and cfg["sources"]==read(ORIGIN) and cfg["scratch"]==256*1024**2
    assert (cfg["builds"],cfg["sections"])==(check() if root is None else check(root))
    menu=schedule(r)
    frame=bags()[0]
    pairs=verify()[1]
    refs=read(INFO)
    assert cfg["order"]==[t[0]["group"] for t in menu]
    rows=[]
    failures=[]
    for j,((pos,records),group) in enumerate(zip(groupby(raw[2:-2],key=lambda t:t["pos"]),menu,strict=True)):
        q=list(records)
        k=group[0]["group"]
        assert j==pos and all(t["group"]==k for t in q)
        assert q[0]["kind"]=="open" and q[0]["cases"]==group
        inputs(q[1],group,pairs,r,frame,refs)
        graphs(q[2],group)
        ok=checks(q[3],group,"before")
        if ok:
            types=() if r==3 else (PHASES if any(x["sync"] for x in group) else PHASES[:2])
            for s,time in zip(types,q[4:-2],strict=True):
                assert time["kind"]=="time" and time["phase"]==s and time["wall_s"]>0
                assert time["order"]==order(group,r,s) and set(time["samples"])==set(time["order"][0])
                for v in time["samples"].values():
                    enough(v)
            ok=checks(q[-2],group,"after")
        else:
            assert len(q)==5
        assert q[-1]["kind"]=="close" and q[-1]["valid"]==ok and q[-1]["seconds"]>0
        if not ok:
            failures.append(k)
        rows.append(q)
    assert failures==raw[-2]["failures"]
    return rows,failures


def main():
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("--smoke",action="store_true")
    cli.add_argument("--run",nargs="+",type=int,choices=range(3),default=(0,1,2))
    cli.add_argument("--out",type=Path,default=ROOT)
    cli.add_argument("--preflight",type=Path,default=DRY)
    opt=cli.parse_args()
    assert opt.out.resolve()!=opt.preflight.resolve()
    if not opt.smoke:
        assert not checked(opt.preflight,3)[1]
    folder=opt.preflight if opt.smoke else opt.out
    for r in ((3,) if opt.smoke else opt.run):
        print("BEGIN",PR,r,now(),flush=True)
        if not (folder/f"{PR}-{r}.jsonl.gz").exists():
            subprocess.run([sys.executable,"-u","-m","experiments.merge.segments","--run",str(r),
                            "--out",str(folder)],check=True)
        _,bad=checked(folder,r)
        print("END",PR,r,now(),"invalid",bad,flush=True)
        assert not bad


if __name__=="__main__":
    main()
