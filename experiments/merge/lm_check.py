"""M. Independent verification of the grid, receipts, timer pairs and dispatch."""
from collections import Counter
import json
from math import prod

import numpy as np

from .build import HERE
from .design import read
from .ggml_report import elapsed
from .graph_report import by
from .lm_design import ARMS,PHASES,SM,cdiv,draw,grid,parts,power,restore,rms_plan,seed,sequence,verify
from .lm_extract import LEDGER,ENDPOINTS
from .lm_frame import OPS,SIDES,TIP,digest,revisions
from .stats import bound,data,pair

TOTAL=940
FAMILY=TOTAL*len(PHASES)*2
LIMITS={"fp32":[1.e-5,1.e-5],"fp16":[.002,.002],"bf16":[.016,.016]}


def manifest():
    rows=verify()
    assert len(rows)==TOTAL and sum(z["panel"] for z in rows)==42
    assert sum(z["core"] and not z["dev"] for z in rows)==128
    assert len({(z["pr"],z["params"]) for z in rows})==len(rows)
    artifacts=read(LEDGER)
    assert len(artifacts)==2*len(OPS)
    table={}
    for p,t in revisions().items():
        builds={s["side"]:s for s in artifacts if int(s["pr"])==p}
        assert set(builds)==set(SIDES)
        for name,v in builds.items():
            assert v["source"]==t[name+"_kernel"]
            assert v["entry"]==ENDPOINTS[OPS[p]] and json.loads(v["files"])["kernel.py"]==v["module"]
            assert len(t["test_sha"])==len(v["module"])==64
        table[p]=builds
    return table


def identify(q,side,cmds):
    x=restore(q)
    op,p=q["op"],q["pr"]
    b,n=len(x.q),sum(x.q)
    new=side=="new"
    kernels=[z for z in cmds if z["kind"]==0]
    assert kernels and all(z["kernel"] and not z["status"] for z in kernels)
    def pick(label):
        z,=[t for t in kernels if label in t["kernel"]]
        return z
    extra={}
    if op=="rms":
        z=pick("rms_norm_kernel")
        blocks,warps,stages=rms_plan(p,x,new)
        extra.update(stages=stages)
        assert z["grid"]==[blocks,1,1] and z["block"]==[warps*32,1,1]
        assert ("add_" in z["kernel"])==(bool(x.residual) or (new and p==4153))
    elif op=="expert":
        if p==3356 and not new:
            z=pick("_start_end_kernel")
            assert z["grid"]==[x.dim,1,1]
        elif p==4529 and new:
            z=pick("_sorted_idx_phase1_kernel")
            xt=pick("_sorted_idx_phase2_kernel")
            assert xt["grid"]==z["grid"]==[cdiv(n*x.h,power(min(x.dim,256))),1,1]
        else:
            z=pick("_get_exp_mask_kernel")
            xt=pick("_get_start_end_kernel")
            assert xt["grid"]==z["grid"]==[n,1,1]
    elif op=="decode":
        z=pick("_fwd_grouped_split_kernel")
        xt=pick("_reduce_split_kernel")
        blocks,k=parts(x)
        assert z["grid"]==[blocks,k if new else 4,b]
        assert xt["grid"]==[b,x.h,1]
        extra.update(split=z["grid"][1])
    elif op=="prefill":
        z=pick("_flash_prefill_fwd_kernel")
        dk=1<<(x.dim.bit_length()-1)
        bm=min(128,max(16,16384//dk))
        assert z["grid"]==[cdiv(max(x.q),bm),x.h,b]
        assert z["block"]==[256 if new else 128,1,1]
        extra.update(bm=bm,bn=bm if new else 32 if dk==256 else 64,
                     stages=(3 if dk<=128 else 2) if new else min(4,max(2,768//dk)))
    elif op=="fill":
        z=pick("_fill_kv_cache_quant_kernel")
        pages=1 if max(x.q)==1 else cdiv(max(x.q),x.page)+1
        assert z["grid"]==([x.h,pages,b] if new else [b,pages,1])
    elif op=="sample":
        z=pick("_multinomial_sampling_kernel")
        assert z["grid"]==[n if new else cdiv(n,8),1,1]
        assert z["block"]==[32 if new else 256,1,1]
    else:
        raise KeyError(p)
    return dict(primary=z["kernel"],bx=z["block"][0],gx=z["grid"][0],gy=z["grid"][1],gz=z["grid"][2],
                shared=z["shared"],kernels=len(kernels),nodes=len(cmds),geometry=json.dumps(cmds,sort_keys=True),
                **extra)


def metadata(q,t):
    x=restore(q)
    meta=t["meta"]
    n=sum(x.q)
    op=q["op"]
    assert len(meta["input"])==64
    assert len(meta["pointers"])==len(meta["strides"])>0
    assert 0<meta["size"]==sum(prod(t) for t in meta["shapes"])
    assert len(meta["types"])==len(meta["shapes"])
    if op=="rms":
        assert meta["shapes"]==[[n,x.h,x.dim]]*(1+x.residual)
        assert meta["contiguous"]==(x.layout=="dense" or n==1)
        assert meta["offset"]==(2048 if x.layout=="key" else 0)
    elif op=="expert":
        assert meta["shapes"]==[[n*x.h],[x.dim],[x.dim]]
        assert x.h<=meta["active"]<=x.dim and meta["mean"]==n*x.h/x.dim
        if x.values=="hot":
            assert meta["active"]==x.h and meta["maximum"]==n
    elif op=="sample":
        assert meta["shapes"]==[[n]]
        assert meta["sorted"]==(x.values!="fixture")
        assert 0<=meta["first"]<=n and 0<=meta["last"]<x.dim
        assert n<=meta["blocks"]<=cdiv(x.dim,128)*n
        if x.values=="front":
            assert meta["last"]==0 and meta["blocks"]==n
    elif op=="fill":
        assert meta["rows"]==n and meta["locations"]==meta["pages"]*x.page
        assert meta["strides"][-1]==[meta["pages"]//len(x.q),1]
        assert meta["size"]==meta["locations"]*x.h*(x.dim*x.bits//8+2)*2
    else:
        assert meta["tokens"]==n+sum(x.prefix) and len(meta["reference"])==64
        assert meta["shapes"]==[[n,x.h,x.dv]]
    return meta


def check_receipts(q,key,check,checks):
    assert set(check["results"])==set(ARMS)
    assert check["valid"]==(check["intact"] and all(v["valid"] for v in check["results"].values()))
    for label,v in check["results"].items():
        assert v["bad"]>=0 and v["valid"]==(v["bad"]==0)
        if q["op"]=="expert":
            assert v["valid"]==all(v[k] for k in ("edges","counts","segments","permutation"))
        elif q["op"] in ("rms","prefill","decode"):
            if v["finite"]:
                assert v["valid"]==(v["fraction"]<=1 and v["aux"])
                assert v["strict"]==(v["fraction"]<=.5 and v["aux"])
            else:
                assert not v["valid"]
        else:
            assert v["valid"]==all(v["exact"])
        checks.append(dict(**key,stage=check["stage"],arm=label,intact=int(check["intact"]),**{
            k:int(t) if isinstance(t,bool) else json.dumps(t) if isinstance(t,list) else t for k,t in v.items()}))


def timer(row):
    assert row["restore"]
    s=elapsed(row)
    noise=pair(s["old"],s["aa"])
    x,y=np.asarray(s["old"]),np.asarray(s["new"])
    return dict(**pair(x,y),aa=noise["ratio"],aalo=noise["lo"],aa_us=noise["delta"],
                wall=row["wall_s"],strict_lo=bound(y/x,FAMILY),
                stable=int(1/1.05<=noise["ratio"]<=1.05 or abs(noise["delta"])<2))


def parse(file,p,r,builds,records,nodes,checks,smoke=False):
    raw=data(file)
    assert raw[0]["seed"]==seed(p,r)
    for f in ("lm.py","lm_grid.csv","lm_inputs.py","lm_design.py","lm_extract.py","lm_frame.py",
              "lm_pairs.csv","lm_modules.csv","driver_graph.py","LM_EXEC.md","LMDEPLOY.md","LM_STRIDE.md"):
        assert raw[0]["digest"][f]==digest((HERE/f).read_bytes())
    info=raw[1]
    assert info["kind"]=="configuration" and (info["pr"],info["run"],info["smoke"])==(p,r,smoke)
    assert info["builds"]==builds[p] and info["tip"]==TIP
    assert info["tol"]==LIMITS and (info["sm"],info["arch"])==(SM,[8,0])
    assert raw[-2]["kind"]=="complete" and raw[-2]["n"]==len(grid(p))
    groups=by(raw[2:-2],("position",))
    assert list(groups)==[(i,) for i in range(len(grid(p)))]
    failures=[]
    for pos,q in enumerate(sequence(p,r)):
        key=dict(pr=p,index=q["index"],run=r)
        batch=groups[pos,]
        assert all(all(t[k]==v for k,v in key.items()) for t in batch)
        a,b=batch[0],batch[-1]
        assert a["kind"]=="case" and a["params"]==q and a["draw"]==draw(q,r)
        assert b["kind"]=="finish" and b["elapsed"]>0
        m=metadata(q,a)
        tests=[t for t in batch if t["kind"]=="check"]
        assert tests and tests[0]["stage"]=="initial"
        for test in tests:
            check_receipts(q,key,test,checks)
        ok=all(t["valid"] for t in tests)
        assert ok==b["valid"]
        if not ok:
            failures.append(key["index"])
        times={v["phase"]:v for v in batch if v["kind"]=="time"}
        memory=0
        if tests[0]["valid"]:
            setup=batch[2]
            assert setup["kind"]=="setup" and set(setup["nodes"])==set(ARMS)
            assert sorted(setup["modes"])==sorted(PHASES)
            memory=setup["allocated"]
            cmd=setup["nodes"]
            canonical=lambda arm:Counter(json.dumps(v,sort_keys=True) for v in cmd[arm])
            assert canonical("old")==canonical("aa")
            for side in SIDES:
                nodes.append(dict(**key,side=side,**identify(q,side,cmd[side])))
            if ok:
                assert [t["stage"] for t in tests]==["initial","capture",*setup["modes"]]
                assert list(times)==([] if smoke else setup["modes"])
                assert len(batch)==3+len(tests)+len(times)
        else:
            assert len(batch)==3 and not times
        meta={k:json.dumps(t) if isinstance(t,(list,dict)) else int(t) if isinstance(t,bool) else t
              for k,t in m.items()}
        records.append(dict(**key,position=pos,draw=a["draw"],valid=int(ok),checks=len(tests)*3,
                            allocated=memory,prepare=a["prepare"],first_s=b["first"],seconds=b["elapsed"],**meta))
        if smoke:
            assert not times
            continue
        for phase in PHASES:
            out=dict(**key,phase=phase,valid=int(ok),seconds=b["elapsed"])
            if phase in times:
                out.update(timer(times[phase]))
            yield out
    assert failures==raw[-2]["failures"]


def preflight(folder,prs=tuple(OPS)):
    builds=manifest()
    for pr in prs:
        records,nodes,checks=[],[],[]
        assert not list(parse(folder/f"{pr}-0.jsonl.gz",pr,0,builds,records,nodes,checks,True))
        print(pr,len(records),"conditions",len(checks),"checks",round(max(v["allocated"] for v in records)/2**30,2),
              "GiB allocated",sum(not q["valid"] for q in records),"invalid",
              [x["index"] for x in records if not x["valid"]][:12],flush=True)
