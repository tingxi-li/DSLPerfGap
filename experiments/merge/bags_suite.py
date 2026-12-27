"""Check all graph branches and negative controls before launching the three runs."""
from argparse import ArgumentParser
from datetime import datetime,timezone
from itertools import groupby
from pathlib import Path
from random import Random
import re
import subprocess
import sys

import numpy as np

from .audit import source
from .bags_build import check
from .bags_design import (DIRECTORY,DRY,MODES,PHASES,arms,blocks,branch,geometry,lengths,phases,schedule,seed,verify)
from .bags_graphs import INFO,describe
from .bags_skew import PROOF
from .bags_source import PRS,SOURCES,digest
from .design import read
from .framework_check import signature
from .light_decisions import enough
from .stats import data,flatten_hw
from .warper_nodes import difference


def right(v,r,g,pairs):
    assert v["kind"]=="inputs"
    first=g[0]
    assert len(v["views"])==2 and set(v["addr"])=={"rows","offsets","indices","warning"}
    ptr=v["addr"]["indices"]
    assert v["views"]==[dict(ptr=ptr,n=first["used"]+i) for i in (0,1)]
    assert all(x>0 and x%128==0 for x in v["addr"].values()) and len(set(v["addr"].values()))==4
    def sha(t):
        assert re.fullmatch("[0-9a-f]{64}",t)
    assert set(v["weights"])==(set(PHASES[2:]) if any(q["module"] for q in g) else set())
    for h in v["weights"].values():
        sha(h)
    items={int(k):x for k,x in v["items"].items()}
    assert sorted(items)==[q["index"] for q in g]
    evidence={int(v["index"]):v["offsets"] for v in read(PROOF)}
    for q in g:
        x=items[q["index"]]
        if q["shape"] and q["policy"]==f'q{q["spacing"]}g1':
            assert x["offsets"]==evidence[q["index"]]
        assert x["bags"]==q["bags"] and x["used"]==q["used"]
        if q["graph"]:
            ref,=[t for t in read(INFO) if (t["graph"],t["orientation"],t["order"],int(t["run"]))==
                  (q["graph"],q["orientation"],q["policy"],r)]
            assert all(str(x[k])==ref[k] for k in ("lengths","histogram","flat","active","empty","peak","maxima"))
        else:
            counts=lengths(q,r)
            assert all(x[k]==v for k,v in describe(counts).items())
            off=np.concatenate(([0],np.cumsum(counts))).astype("<i"+str(q["bits"]//8))
            assert x["offsets"]==digest(off.tobytes())
            assert x["flat"]==items[first["index"]]["flat"]
        sha(x["flat"])
        sha(x["offsets"])
        assert set(x["outputs"])==set(phases(q)[2:])
        for o in x["outputs"].values():
            sha(o["result"])
            sha(o["canonical"])
            assert o["rows"]==x["bags"]-(0 if q["graph"] else x["empty"])
    for e in pairs:
        if e["group"]!=first["group"] or e["category"]=="length":
            continue
        a,b=items[e["source"]],items[e["target"]]
        assert a["histogram"]==b["histogram"]
        if e["category"]=="unused":
            for k in ("flat","offsets","lengths"):
                assert a[k]==b[k]
        if e["module"]:
            for s in PHASES[2:]:
                assert a["outputs"][s]["canonical"]==b["outputs"][s]["canonical"]
                if e["category"]=="unused":
                    assert a["outputs"][s]==b["outputs"][s]


def setup(x,g,sm):
    assert x["kind"]=="setup"
    graphs={(v["scope"],v["padding"],v["arm"]):v["nodes"] for v in x["graphs"]}
    expected={(s,t["padding"],a) for t in g for s in ("op",*phases(t)[2:])
              for a in arms("write" if s=="op" else s)}
    assert len(graphs)==len(x["graphs"]) and set(graphs)==expected
    signatures={}
    for (s,z,a),seq in graphs.items():
        t=next(t for t in g if t["padding"]==z)
        assert seq and all(x["kind"]!=0 or x["status"]==0 and x["kernel"] for x in seq)
        k,=[x for x in seq if x["kind"]==0 and "bounds_check_indices_kernel" in x["kernel"]]
        tag="thread_per_bag" if branch(t,a)=="thread" else "v2"
        itype="l" if t["bits"]==64 else "i"
        mode=str(MODES[t["pr"]])
        assert "bounds_check_indices_kernel_"+tag+"I"+itype+"Lb0ELN10fbgemm_gpu15BoundsCheckModeE"+mode+"EEv" in k["kernel"]
        assert (k["grid"],k["block"])==geometry(t,a,sm),(t,a,k)
        if s=="op":
            assert signature(seq,True)==signature(graphs[s,z,"old" if a=="aa" else a],True)
            if a=="new":
                assert signature(seq,True)==signature(graphs[s,z,"thread" if tag=="thread_per_bag" else "off"],True)
        else:
            other=difference(seq,graphs["op",z,a])
            assert any(v["kind"]==0 and "embedding_bag" in v["kernel"].lower().replace("embeddingbag","embedding_bag")
                       for v in other),other
            rest=signature(other,True)
            assert signatures.setdefault(s,rest)==rest
    return graphs


def verify_checks(x,g,stage):
    assert x["kind"]=="check" and x["stage"]==stage
    expected=[(t["index"],s,a) for t in g for s in ("op",*phases(t)[2:])
              for a in arms("write" if s=="op" else s)]
    assert expected==[(v["index"],v["scope"],v["arm"]) for v in x["seen"]]
    ok=all(v["warning"]==0 and v["intact"] and v["exact"] for v in x["seen"])
    assert x["valid"]==ok
    return ok


def negative(x,g,graphs,seen):
    assert x["kind"]=="negative"
    need=set()
    for s,z,a in graphs:
        if s=="op":
            q=next(t for t in g if t["padding"]==z)
            need.add((q["bits"],a,z,q["new"] if a=="new" else ""))
    missing=need-seen
    m=g[0]["used"]
    assert len(missing)==len(x["probes"]) and missing=={tuple(t["key"]) for t in x["probes"]}
    seen.update(need)
    assert all(t["indices"]==[0,m//2,m-1] for t in x["probes"])
    return all(t["repaired"] and t["count"]==3 for t in x["probes"])


def checked(folder,p,r,root=None):
    bs,ss=check() if root is None else check(root)
    _,pairs=verify()
    def select(rows):
        return [x for x in rows if int(x["pr"])==p]
    raw=data(folder/f"{p}-{r}.jsonl.gz")
    assert all(t["other"]==0 for t in flatten_hw(raw))
    assert raw[0]["seed"]==seed(p,r) and all(source(k,v) for k,v in raw[0]["digest"].items())
    assert raw[1]["kind"]=="config" and raw[-2]["kind"]=="complete" and raw[-1]["allocated"]>0
    assert all((v["pr"],v["run"])==(p,r) for v in raw[1:-1])
    cfg=raw[1]
    assert cfg["scratch"]==256*1024**2 and cfg["sm"]>0
    assert cfg["builds"]==select(bs) and cfg["sections"]==select(ss) and cfg["sources"]==select(read(SOURCES))
    plan=schedule(p,r)
    assert cfg["order"]==[g[0]["group"] for g in plan]
    probes=set()
    failures=[]
    groups=[]
    for j,((pos,records),g) in enumerate(zip(groupby(raw[2:-2],key=lambda t:t["pos"]),plan,strict=True)):
        v=list(records)
        idx=g[0]["group"]
        assert pos==j and all(t["group"]==idx for t in v)
        assert v[0]["kind"]=="open" and v[0]["cases"]==g
        right(v[1],r,g,pairs)
        nodes=setup(v[2],g,cfg["sm"])
        ok=verify_checks(v[3],g,"before")
        if ok:
            ok=verify_checks(v[-2],g,"after")
            if r==3:
                assert len(v)==7
                ok=negative(v[4],g,nodes,probes) and ok
            else:
                types=PHASES if any(t["module"] for t in g) else PHASES[:2]
                for tm,s in zip(v[4:-2],types,strict=True):
                    assert tm["kind"]=="time" and tm["phase"]==s and tm["wall_s"]>0
                    assert tm["order"]==blocks(p,r,idx,g,s) and set(tm["samples"])==set(tm["order"][0])
                    for a,samples in tm["samples"].items():
                        enough(samples)
        else:
            assert len(v)==5
        assert v[-1]["kind"]=="close" and v[-1]["valid"]==ok and v[-1]["seconds"]>0
        if not ok:
            failures.append(idx)
        groups.append(v)
    assert raw[-2]["failures"]==failures
    return groups,failures


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def main():
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("--out",type=Path,default=DIRECTORY)
    cli.add_argument("--preflight",type=Path,default=DRY)
    cli.add_argument("--smoke",action="store_true")
    cli.add_argument("--pr",type=int,nargs="+",choices=PRS,default=PRS)
    cli.add_argument("--run",type=int,nargs="+",choices=range(3),default=(0,1,2))
    opt=cli.parse_args()
    assert opt.preflight.resolve()!=opt.out.resolve()
    folder=opt.preflight if opt.smoke else opt.out
    failures=[]
    for r in ((3,) if opt.smoke else opt.run):
        work=list(opt.pr)
        Random(96731+r).shuffle(work)
        for p in work:
            print("BEGIN",p,r,now(),flush=True)
            try:
                if not opt.smoke:
                    assert not checked(opt.preflight,p,3)[1]
                if not (folder/f"{p}-{r}.jsonl.gz").exists():
                    subprocess.run([sys.executable,"-u","-m","experiments.merge.bags","--pr",str(p),
                                    "--run",str(r),"--out",str(folder)],check=True)
                _,bad=checked(folder,p,r)
                if bad:
                    failures.append((p,r))
                print("END",p,r,now(),"invalid",bad,flush=True)
            except Exception as exc:
                import traceback
                traceback.print_exc()
                print("ERROR",p,r,repr(exc),flush=True)
                failures.append((p,r))
    if failures:
        raise RuntimeError(failures)


if __name__=="__main__":
    main()
