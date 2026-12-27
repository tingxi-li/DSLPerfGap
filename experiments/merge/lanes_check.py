"""Offline validation of sample, workloads, paired checks and actual launches in L."""
import json
from math import prod

import numpy as np

from .aten_build import FLAGS,TIP
from .aten_frame import FRAME,digest
from .build import HERE,RESULTS
from .design import read
from .ggml_report import elapsed
from .graph_report import by
from .lanes_build import MANIFEST
from .lanes_design import ARMS,ITEMSIZE,PHASES,draw,grid,output,seed,sequence,verify
from .lanes_evidence import EVIDENCE,META,restore
from .lanes_extract import FILES,SELECT,exported,source_files
from .lanes_frame import SCOPE,revisions,selection
from .stats import bound,data,pair

TESTS=804*2*2
TYPES={"i8":"int8","i64":"int64","fp16":"float16","bf16":"bfloat16","fp32":"float32","fp64":"float64"}


def manifest(root):
    work=verify()
    assert len(work)==804 and sum(v["panel"] for v in work)==84
    assert sum(v["occurrences"] for v in work)==88
    assert sum(v["core"] and not v["dev"] for v in work)==112
    frame=read(FRAME)
    scope=list(selection())
    assert len(scope)==33 and read(SCOPE)==[{k:str(x) for k,x in v.items()} for v in scope]
    assert not set(z["new"] for z in frame if z["action"]=="include").intersection(z["new"] for z in scope)
    versions=revisions()
    assert len(versions)==7 and len({r["author"] for r in versions.values()})==6
    notes={int(r["pr"]):r for r in read(META)}
    assert set(notes)==set(versions)==set(SELECT)
    for r in scope:
        if r["include"]:
            x=frame[r["ordinal"]]
            p=int(x["pr"])
            v=versions[p]
            assert v["old"]!=v["new"] and v["path"]==FILES[SELECT[p]]
            assert all(v[k]==x[k] for k in ("old","new","pr","date","author","url"))
            assert notes[p]["landing"].endswith(v["new"]) and notes[p]["record"]==v["url"]
            assert notes[p]["evidence"]==EVIDENCE[p][0] and notes[p]["api_merged"]=="0"
            assert len(notes[p]["body_hash"])==64
            for side in ("old","new"):
                files=json.loads(v[side+"_files"])
                assert files[v["path"]]==v[side+"_source"]
                assert set(files)==set(source_files(p,side))
    logs=read(root/MANIFEST)
    assert len(logs)==len({x["symbol"] for x in logs})==2*len(SELECT)
    assert len({x["command"] for x in logs})==len({x["arch"] for x in logs})==1
    out={}
    for p,z in versions.items():
        rows=[x for x in logs if int(x["pr"])==p]
        assert [x["side"] for x in rows]==["old","new"]
        for x in rows:
            s=x["side"]
            assert x["symbol"]==exported(p,s) and x["api"]==TIP and x["revision"]==z[s]
            assert x["original"]==z[s+"_source"]
            flags=[("-arch=sm_"+x["arch"] if f.startswith("-arch=sm_") else f) for f in FLAGS]
            assert x["command"]==digest("\n".join(flags))
            assert all(len(x[k])==64 for k in ("original","retained","adapted","compiled"))
        assert all(rows[0][k]!=rows[1][k] for k in ("retained","adapted","compiled"))
        out[p]=rows
    return out


def ceil(n,d):
    return (n+d-1)//d


def identify(q,side,cmd):
    job=restore(q)
    op=q["op"]
    branch=q[side]
    kernels=[t for t in cmd if t["kind"]==0]
    assert kernels and all(v["status"]==0 and v["kernel"] and min(v["grid"]+v["block"])>=1 for v in kernels)
    if op=="histc":
        code={"old":{"shared":0,"multi":1,"global":2},"new":{"shared":0,"global":1}}[side][branch]
        k,=[k for k in kernels if "kernelHistogram1D" in k["kernel"]]
        assert "CUDAHistogramMemoryTypeE"+str(code)+"E" in k["kernel"]
        assert k["shared"]==(job.params[0]*4+8 if branch=="shared" else 0)
        return k
    k,=kernels
    symbol,block,g=k["kernel"],k["block"],k["grid"]
    if op=="repeat":
        r=32 if branch=="warp" else 1
        assert "compute_cuda_kernel" in symbol and block==[512,1,1]
        assert g==[min(2048,ceil(job.shape[0]*r,512)),1,1]
    elif op=="triangle":
        lanes=8//ITEMSIZE[job.dtype] if side=="new" else 1
        rows=prod(job.shape[:-1])
        assert "triu_tril_kernel" in symbol
        assert g==[ceil(rows*ceil(job.shape[-1],lanes),block[0]),1,1]
        if side=="new":
            assert f'Li{lanes}ELb{job.params[2]}E' in symbol and block==[128,1,1]
    elif op=="cumsum":
        assert "tensor_kernel_scan_innermost_dim" in symbol and block==[16,32,1]
        assert g==[ceil(job.shape[0],32),1,1]
    elif op=="depthwise":
        kw=0 if branch=="generic" else job.params[1]
        code="_generic" if branch=="bounds" else "ILi"+str(kw)+"E"
        assert "conv_depthwise2d_forward_kernel"+code in symbol
        assert g==[ceil(prod(output(q["pr"],job)),block[0]),1,1]
    elif op=="select":
        tag="indexSelectSmallIndex" if branch=="small" else "indexSelectLargeIndex"
        assert tag in symbol
    else:
        assert op=="gather"
        if branch=="vec16":
            assert "vectorized_gather_kernel" in symbol
            width=job.shape[1]*ITEMSIZE[job.dtype]
            assert g==[job.params[0],ceil(width,256*16),1]
            assert block==[min(32*ceil(width,32*16),256),1,1]
        else:
            assert "_scatter_gather_elementwise_kernel" in symbol
    return k


def validate(q,t,sources):
    job=restore(q)
    op=q["op"]
    offset=q["xoff"]*ITEMSIZE[job.dtype]%16
    assert t["layout"]==[offset,0,0] and t["dtype"]=="torch."+TYPES[job.dtype]
    assert bool(t["inplace"])==(op=="triangle" and bool(job.params[2]))
    meta=t["meta"]
    actual=meta["source"]
    assert len(actual)==64
    key=(q["source_id"],q["values"])
    assert actual==sources.setdefault(key,actual)
    n=0
    if job.values=="script":
        assert len(meta["repeats"])==24 and min(meta["repeats"])>=100 and max(meta["repeats"])<1600
        n=sum(meta["repeats"])
        assert meta["indices"]==n and meta["distinct"]==24
        assert meta["repeats"]==sources.setdefault("repeats",meta["repeats"])
        assert actual==sources.setdefault(("script",job.dtype),actual)
    if op in ("gather","select"):
        if job.values=="one":
            assert meta["distinct"]==1
        if op=="select":
            assert meta["istride"]==[1]
        else:
            assert meta["istride"][-1]==int(job.layout=="dense")
    elif op=="repeat":
        assert 0<meta["active"]<=job.shape[0] and 0<meta["largest"]<=job.params[0]
    elif op=="histc":
        assert 0<meta["active"]<=job.params[0] and 0<meta["largest"]<=job.shape[0]
    assert t["shape"]==list(output(q["pr"],job,n))
    args={"select":[],"gather":list(job.params[1:]),"depthwise":list(job.params[2:])}
    assert t["args"]==args.get(op,list(job.params))
    return meta


def parse(path,p,r,artifacts,records,nodes,smoke=False):
    raw=data(path)
    assert raw[0]["seed"]==seed(p,r)
    for name in ("lanes.py","lanes_grid.csv","lanes_inputs.py","lanes_design.py","lanes_build.py",
                 "driver_graph.py","LANES_EXEC.md"):
        assert raw[0]["digest"][name]==digest((HERE/name).read_bytes())
    g=raw[1]
    assert g["kind"]=="configuration" and (g["pr"],g["run"],g["smoke"])==(p,r,smoke)
    assert g["builds"]==artifacts[p] and g["shared"]==49152
    assert raw[-2]["kind"]=="complete" and raw[-2]["n"]==len(grid(p))
    groups=by(raw[2:-2],("position",))
    assert list(groups)==[(j,) for j in range(len(grid(p)))]
    failed=[]
    sources={}
    for pos,q in enumerate(sequence(p,r)):
        section=groups[pos,]
        a,b=section[0],section[-1]
        key=dict(pr=p,index=q["index"],run=r)
        assert all(all(t[k]==v for k,v in key.items()) for t in section)
        assert a["kind"]=="case" and a["params"]==q and a["draw"]==draw(q,r)
        m=validate(q,a,sources)
        assert b["kind"]=="finish" and b["elapsed"]>0
        ck=[v for v in section if v["kind"]=="check"]
        assert ck and ck[0]["stage"]=="initial"
        for h in ck:
            assert set(h["exact"])==set(ARMS)
            assert h["valid"]==(h["intact"] and h["guards"] and all(h["exact"].values()))
        valid=all(v["valid"] for v in ck)
        assert valid==b["valid"]
        if not valid:
            failed.append(q["index"])
        records.append(dict(**key,position=pos,source=m["source"],shape="x".join(map(str,a["shape"])),
                 checks=len(ck),exact=sum(sum(t["exact"].values()) for t in ck),
                 intact=int(all(t["intact"] and t["guards"] for t in ck)),valid=int(valid),
                 elapsed=b["elapsed"],active=m.get("active"),largest=m.get("largest"),
                 distinct=m.get("distinct"),indices=m.get("indices"),xmod=a["layout"][0]))
        times={t["phase"]:t for t in section if t["kind"]=="time"}
        if ck[0]["valid"]:
            z=section[2]
            assert z["kind"]=="setup" and set(z["nodes"])==set(ARMS)
            assert sorted(z["modes"])==sorted(PHASES) and z["nodes"]["old"]==z["nodes"]["aa"]
            for side in ("old","new"):
                cmds=z["nodes"][side]
                k=identify(q,side,cmds)
                nodes.append(dict(**key,side=side,route=q[side],calls=len(cmds),
                        bx=k["block"][0],by=k["block"][1],gx=k["grid"][0],gy=k["grid"][1],
                        shared=k["shared"],nodes=json.dumps(cmds,sort_keys=True)))
            if valid:
                assert [t["stage"] for t in ck]==["initial","capture",*z["modes"]]
                assert list(times)==([] if smoke else z["modes"])
                assert len(section)==3+len(ck)+len(times)
        else:
            assert len(section)==3 and not times
        if smoke:
            assert not times
            continue
        for ph in PHASES:
            v=dict(**key,phase=ph,valid=int(valid),seconds=b["elapsed"])
            if ph in times:
                assert times[ph]["restore"]
                s=elapsed(times[ph])
                noise=pair(s["old"],s["aa"])
                before,after=np.asarray(s["old"]),np.asarray(s["new"])
                v.update(**pair(before,after),aa=noise["ratio"],aalo=noise["lo"],aa_us=noise["delta"],
                         wall=times[ph]["wall_s"],strict_lo=bound(after/before,TESTS),
                         stable=int(1/1.05<=noise["ratio"]<=1.05 or abs(noise["delta"])<2))
            yield v
    assert failed==raw[-2]["failures"]


def preflight(folder,prs=tuple(SELECT)):
    files=manifest(RESULTS)
    for p in prs:
        cases,nodes=[],[]
        assert not list(parse(folder/f"{p}-0.jsonl.gz",p,0,files,cases,nodes,True))
        print("Checked",p,len(cases),len(nodes),"invalid",[v["index"] for v in cases if not v["valid"]],flush=True)
