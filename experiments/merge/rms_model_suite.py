"""Validate all operator, decoder and logit records before considering paired timings."""
from argparse import ArgumentParser
from collections import Counter
from datetime import datetime,timezone
from itertools import groupby
from pathlib import Path
from random import Random
import subprocess
import sys

from .audit import source
from .build import RESULTS,HERE
from .design import read
from .framework_check import signature
from .greedy_plan import documents
from .rms_model_plan import ARMS,MODELS,PHASES,expected,gate,plan,names,seed
from .stats import data,flatten_hw
from .unit_dispatch_build import RMS,validate
from .warper_design import verify

ROOT=RESULTS/"rms_model"
DRY=HERE/"attempts/rms_model_preflight"


def trace(t,arm,phase,v):
    actual=Counter()
    for evt in v["kernels"]:
        u=evt["kernel"]
        assert evt["kind"]==evt["status"]==0 and min(evt["block"]+evt["grid"])>0
        if "cuApplyRMSNorm_" in u:
            kind="old"
        elif "vectorized_rms_norm_kernel" in u:
            kind,=[f"v{i}" for i in (4,8) if f"fLi{i}E" in u]
        elif "RMSNormForwardCUDAKernel" in u:
            kind="apply"
        else:
            assert "RowwiseMomentsCUDAKernel" in u
            kind="split"
        actual[kind]+=1
    assert actual.pop("apply",0)==actual["split"]
    assert actual==v["hist"]==expected(t,arm,phase)
    assert v["count"]==len(v["kernels"])+v["rest"]
    assert v["rest"]>100 if phase=="model" else v["rest"]==0
    assert v["rms"]==signature(v["kernels"],True)


def checked(folder,key,r,root=RESULTS):
    raw=data(folder/f"{key}-{r}.jsonl.gz")
    header=raw[1]
    assert raw[0]["seed"]==seed(key,r) and all(source(f,h) for f,h in raw[0]["digest"].items())
    assert (header["model"],header["run"],header["smoke"])==(key,r,r==3)
    assert header["dtype"]=="torch.bfloat16" and header["epsilon"]==1e-5
    assert header["builds"]==[z for z in read(root/"framework_builds.csv") if int(z["pr"])==RMS]
    assert header["controls"]==validate(root)[0]
    weights,sources=verify()
    assert header["source"]==sources
    assert [q for q in weights if q["model"]==key]==[{k:str(v) for k,v in x.items()} for x in header["weights"]]
    assert raw[-2]["kind"]=="complete" and raw[-2]["count"]==8
    assert all(t["other"]==0 for t in flatten_hw(raw))
    tasks=plan(key,r)
    assert tasks==header["cases"]
    chunks=groupby(raw[2:-2],lambda t:t["pos"])
    for pos,(t,(j,group)) in enumerate(zip(tasks,chunks,strict=True)):
        rows=list(group)
        assert pos==j and all((e["run"],e["model"],e["index"])==(r,key,t["index"]) for e in rows)
        c=rows[0]
        assert c["kind"]=="case" and c["params"]==t and c["documents"]==documents(key,r,t["batch"])
        assert c["alignment"]==[[0,2]]*t["sites"]
        assert rows[-1]["kind"]=="finish" and rows[-1]["valid"] and rows[-1]["seconds"]>0
        assert Counter(v["kind"] for v in rows)==dict(case=1,reference=10,graphs=3,finish=1,**({} if r==3 else {"time":3}))
        matches={v["arm"]:v for v in rows if v["kind"]=="reference"}
        assert set(matches)==set(ARMS)
        for a,v in matches.items():
            assert len(v["local"])==t["sites"] and all(0<=z[k]<=1 for z in v["local"] for k in ("a","y"))
            assert v["old"]==v["shifted"]
            for k in ("stock","old"):
                assert v[k]["finite"] and 0<=v[k]["rel"] and 0<=v[k]["peak"]
                if v[k]["equal"]:
                    assert v[k]["strict"] and v[k]["rel"]==0 and v[k]["peak"]==0 and gate(v[k])
            assert len(v["digest"])==64
        assert all(matches[a]["old"]["equal"] for a in ("old","aa","old1","aa1"))
        assert matches["new1"]["digest"]==matches["split"]["digest"]
        if t["native"]=="v4":
            assert matches["new"]["digest"]==matches["four"]["digest"]
        graphs={v["phase"]:v for v in rows if v["kind"]=="graphs"}
        assert set(graphs)==set(PHASES)
        assert len({g["activations"] for g in graphs.values()})==1
        clocks={v["phase"]:v for v in rows if v["kind"]=="time"}
        assert set(clocks)==(set() if r==3 else set(PHASES))
        for phase,g in graphs.items():
            assert set(g["nodes"])==set(names(phase))==set(g["verified"])
            assert len({node["other"] for node in g["nodes"].values()})==1
            for a,node in g["nodes"].items():
                trace(t,a,phase,node)
                if phase=="model":
                    assert node["rms"]==graphs["sequence"]["nodes"][a]["rms"]
                    assert g["verified"][a]==matches[a]["digest"]
                else:
                    assert all(0<=g["verified"][a][k]<=1 for k in ("a","y"))
            if r==3:
                continue
            time=clocks[phase]
            assert time["prep"]=="evict" and time["inner"]==1 and time["wall_s"]>0
            assert set(time["samples"])=={"norm_"+a for a in names(phase)}
            assert len(time["order"])==31 and all(sorted(v)==sorted(time["samples"]) for v in time["order"])
            assert all(len(v)==31 and min(v)>0 for v in time["samples"].values())
        yield t,c,matches,graphs,clocks


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def main():
    p=ArgumentParser()
    p.add_argument("--smoke",action="store_true")
    p.add_argument("--model",nargs="+",choices=MODELS,default=tuple(MODELS))
    p.add_argument("--run",type=int,nargs="+",choices=(0,1,2),default=(0,1,2))
    p.add_argument("--out",type=Path,default=ROOT)
    p.add_argument("--preflight",type=Path,default=DRY)
    a=p.parse_args()
    assert a.preflight.resolve()!=a.out.resolve()
    if not a.smoke:
        for k in MODELS:
            assert len(list(checked(a.preflight,k,3)))==8
    dest=a.preflight if a.smoke else a.out
    for r in ((3,) if a.smoke else a.run):
        keys=list(a.model)
        Random(70159122+37*r).shuffle(keys)
        for key in keys:
            print("BEGIN",key,r,now(),flush=True)
            if not (dest/f"{key}-{r}.jsonl.gz").is_file():
                subprocess.run([sys.executable,"-u","-m","experiments.merge.rms_model","--model",key,
                                "--run",str(r),"--out",str(dest)],check=True)
            result=list(checked(dest,key,r))
            print("END",key,r,now(),"cases",len(result),flush=True)


if __name__=="__main__":
    main()
