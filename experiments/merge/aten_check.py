"""K. Offline checks of source inclusion, input identity and CUDA graph dispatch."""
from collections import Counter
import json

import numpy as np

from .aten_build import MANIFEST
from .aten_design import (ARMS,ITEMSIZE,PHASES,draw,grid,sequence,seed,verify)
from .aten_evidence import EVIDENCE,META
from .aten_extract import FOLDER,SELECT,FILES,name
from .aten_frame import (FRAME,FLOW,START,TIP,classify,digest,revisions,source_files)
from .build import HERE,RESULTS
from .design import read
from .ggml_report import elapsed
from .graph_report import by
from .stats import bound,data,pair

LIMITS={"fp32":[5e-5,2e-4],"fp16":[.002,.005],"bf16":[.01,.02]}
TIMER_COUNT=1223*2*2


def manifest(root):
    inputs=verify()
    flow,=read(FLOW)
    ledger=read(FRAME)
    assert flow["tip"]==TIP and flow["cut"]==START and int(flow["directory"])==len(ledger)==198
    assert len(inputs)==1223 and sum(q["panel"] for q in inputs)==225
    assert sum(q["occurrences"] for q in inputs)==227
    assert sum(int(x["scope"]) for x in ledger)==int(flow["scope"])==31
    assert sum(int(x["inplace"]) for x in ledger)==int(flow["in_place"])==175
    chosen={int(x["pr"]):x for x in ledger if x["action"]=="include"}
    assert len(chosen)==int(flow["changes"])==len(SELECT)
    assert len({x["author"] for x in chosen.values()})==int(flow["authors"])
    assert all(v["new"]!=v["old"] for v in ledger)
    assert len(set(x["new"] for x in ledger))==len(ledger)
    version=revisions()
    documentation={int(x["pr"]):x for x in read(META)}
    assert set(documentation)==set(SELECT)==set(chosen)
    for pr,x in chosen.items():
        v=version[pr]
        assert all(v[k]==x[k] for k in ("old","new","pr","date","author","url"))
        assert documentation[pr]["landing"].endswith(x["new"])
        assert documentation[pr]["evidence"]==EVIDENCE[pr][0] and documentation[pr]["api_merged"]=="0"
        assert v["old_source"]!=v["new_source"] and v["path"]==FILES[v["op"]]
        changes=json.loads(x["changes"])
        assert classify(pr,"selected",changes)[0]=="include"
        for side in ("old","new"):
            assert json.loads(v[side+"_files"])[v["path"]]==v[side+"_source"]
    rows=read(root/MANIFEST)
    assert len(rows)==2*len(SELECT) and len({x["symbol"] for x in rows})==len(rows)
    assert len({x["command"] for x in rows})==len({x["arch"] for x in rows})==1
    grouped={}
    for pr,z in version.items():
        part=[q for q in rows if int(q["pr"])==pr]
        assert [q["side"] for q in part]==["old","new"]
        for q in part:
            side=q["side"]
            assert q["symbol"]==name(pr,side) and q["api"]==TIP and q["revision"]==z[side]
            assert q["original"]==z[side+"_source"]
            assert all(len(q[k])==64 for k in ("original","retained","adapted","command","compiled"))
        assert all(part[0][k]!=part[1][k] for k in ("retained","adapted","compiled"))
        grouped[pr]=part
    return grouped


def identify(q,side,commands):
    """Check dispatch from CUDA graph node metadata. No profiler required."""
    assert commands and all(t.get("status",0)==0 for t in commands)
    kernels=[t for t in commands if t["kind"]==0]
    assert all(v["kernel"] and min(v["grid"]+v["block"])>=1 for v in kernels)
    symbols=[v["kernel"] for v in kernels]
    assert symbols
    route=q[side]
    op=q["op"]
    if op=="layer":
        expected=["vectorized_layer_norm_kernel"] if route=="vector" else [
            "RowwiseMomentsCUDAKernel","LayerNormForwardCUDAKernel"]
        assert all(tag in actual for tag,actual in zip(expected,symbols,strict=True))
    elif op=="group":
        assert len(symbols)==(2 if route.endswith("1d") else 3)
        first=next(v for v in kernels if "RowwiseMomentsCUDAKernel" in v["kernel"])
        assert first["block"]==[32 if route.startswith("warp") else 512,1,1]
        if side=="old":
            expected="GroupNormForwardSimpleCUDAKernel" if route=="simple" else "GroupNormForwardCUDAKernel"
            assert any(expected in s for s in symbols)
        if not route.endswith("1d"):
            assert any("ComputeFusedParamsCUDAKernel" in s for s in symbols)
    elif op=="masked":
        if route=="masked":
            assert len(kernels)==1 and "softmax_warp_forward" in symbols[0]
        else:
            assert len(kernels)>=3 and any("softmax_warp_forward" in s or "cunn_SoftMaxForward" in s for s in symbols)
    else:
        expected={"persistent":"softmax_warp_forward","register":"cunn_SoftMaxForwardReg",
                  "shared":"cunn_SoftMaxForwardSmem","general":"cunn_SoftMaxForward"}[route]
        assert len(symbols)==1 and expected in symbols[0],(q["pr"],side,q["index"],route,symbols)
        if route=="general":
            assert not any(z in symbols[0] for z in ("ForwardReg","ForwardSmem"))


def reference(q,row):
    assert row["kind"]=="reference" and set(row["checks"])==set(ARMS)
    for records in row["checks"].values():
        assert len(records)==(3 if q["op"] in ("layer","group") else 1)
        for j,t in enumerate(records):
            assert t["total"]==(q["size"] if not j else q["rows"]) and t["ymod"]==0
            assert t["valid"]==(t["finite"] and t["bad"]==0)
            if t["finite"]:
                assert t["max_abs"]>=0 and t["max_fraction"]>=0
                assert (t["max_fraction"]<=1)==(t["bad"]==0)
    assert row["valid"]==(row["aa_equal"] and all(a["valid"] for v in row["checks"].values() for a in v))
    assert row["checks"]["aa"]==row["checks"]["old"] or not row["valid"]
    return {name+str(i):v for name,records in row["checks"].items() if name!="aa"
            for i,v in enumerate(records)}


def parse(path,p,r,artifacts,records,checks,nodes,smoke=False):
    raw=data(path)
    assert raw[0]["seed"]==seed(p,r)
    for f in ("aten.py","aten_grid.csv","aten_design.py","aten_build.py","aten_extract.py","ATEN_EXEC.md"):
        assert raw[0]["digest"][f]==digest((HERE/f).read_bytes())
    g=raw[1]
    assert g["kind"]=="configuration" and (g["pr"],g["run"],g["smoke"])==(p,r,smoke)
    assert g["builds"]==artifacts[p] and g["tolerance"]==LIMITS and g["eps"]==1e-5
    assert g["shared"] in (None,49152)
    assert raw[-2]["kind"]=="complete" and raw[-2]["n"]==len(grid(p))
    groups=by(raw[2:-2],("position",))
    assert list(groups)==[(j,) for j in range(len(grid(p)))]
    failures=[]
    sources={}
    for pos,q in enumerate(sequence(p,r)):
        section=groups[pos,]
        x=section[0]
        key=dict(pr=p,index=q["index"],run=r)
        assert all(all(t[k]==v for k,v in key.items()) for t in section)
        assert x["kind"]=="case" and x["params"]==q and x["draw"]==draw(q,r)
        assert x["layout"]==[q[k]*ITEMSIZE[q["dtype"]]%32 for k in ("xoff","woff","boff")]
        assert len(x["hashes"])==3 and all(len(v)==64 for v in x["hashes"])
        source=q["source_id"]
        assert x["hashes"]==sources.setdefault((source,q["values"]),x["hashes"])
        assert x["hashes"][0]==sources.setdefault(source,x["hashes"][0])
        ref=section[1]
        for name,z in reference(q,ref).items():
            checks.append(dict(**key,arm=name[:-1],output=int(name[-1]),**z))
        end=section[-1]
        assert end["kind"]=="finish" and end["elapsed"]>0
        ck=[t for t in section if t["kind"]=="check"]
        for t in ck:
            assert set(t["equal"])==set(ARMS)
            assert t["valid"]==(all(t["equal"].values()) and t["intact"] and t["guards"])
        assert ck and ck[0]["stage"]=="initial"
        ok=ref["valid"] and all(t["valid"] for t in ck)
        assert ok==end["valid"]
        if not ok:
            failures.append(q["index"])
        records.append(dict(**key,position=pos,draw=x["draw"],x=x["hashes"][0],
                            w=x["hashes"][1],b=x["hashes"][2],layout=q["layout"],
                            valid=int(ok),reference=int(ref["valid"]),same=int(ref["same"]),
                            equal_aa=int(ref["aa_equal"]),seconds=end["elapsed"]))
        times={t["phase"]:t for t in section if t["kind"]=="time"}
        if ref["valid"] and ck[0]["valid"]:
            meta=section[3]
            assert meta["kind"]=="setup" and set(meta["nodes"])==set(ARMS)
            assert meta["nodes"]["old"]==meta["nodes"]["aa"]
            assert sorted(meta["modes"])==sorted(PHASES)
            if ok:
                assert [z["stage"] for z in ck]==["initial","capture",*meta["modes"]]
                assert list(times)==([] if smoke else meta["modes"])
                assert len(section)==4+len(ck)+len(times)
            for side in ("old","new"):
                commands=meta["nodes"][side]
                identify(q,side,commands)
                nodes.append(dict(**key,side=side,path=q[side],calls=len(commands),
                                  nodes=json.dumps(commands,sort_keys=True)))
        else:
            assert not times and len(section)==4
        if smoke:
            assert not times
            continue
        for ph in PHASES:
            trial=dict(**key,phase=ph,valid=int(ok),seconds=end["elapsed"])
            if ph in times:
                s=elapsed(times[ph])
                noise=pair(s["old"],s["aa"])
                a,b=np.asarray(s["old"]),np.asarray(s["new"])
                trial.update(**pair(a,b),aa=noise["ratio"],aalo=noise["lo"],aa_us=noise["delta"],
                             wall=times[ph]["wall_s"],strict_lo=bound(b/a,TIMER_COUNT),
                             stable=int(1/1.05<=noise["ratio"]<=1.05 or abs(noise["delta"])<2))
            yield trial
    assert failures==raw[-2]["failures"]


def preflight(folder,prs=tuple(SELECT)):
    lib=manifest(RESULTS)
    for p in prs:
        t,c,k=[],[],[]
        assert not list(parse(folder/f"{p}-0.jsonl.gz",p,0,lib,t,c,k,True))
        print("Checked",p,len(t),len(c),len(k),"invalid",[q["index"] for q in t if not q["valid"]],flush=True)
