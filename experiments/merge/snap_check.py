"""Offline checks on graph sources, programming, full outputs, timing and A/A controls."""
import json

import numpy as np

from .aten_build import FLAGS,TIP
from .aten_frame import digest
from .build import RESULTS
from .design import read
from .ggml_report import elapsed
from .graph_report import by
from .lanes_check import manifest
from .snap_build import MANIFEST,HEADER
from .snap_design import FILL,PATH,GROUPS,PHASES,ROUNDS,grid,seed,sequence
from .stats import bound,data,pair

COUNT=163
CONTRASTS={
    "fill":(("old","new"),("old","aa"),("old","new_fewer"),("old_more","new"),
            ("old","old_more"),("new","new_fewer"),*(("old",arm) for arm in GROUPS),
            ("group1","new")),
    "ptr":(("old","new"),("old","aa"),("new","stock")),
}


def builds(root):
    b,=read(root/MANIFEST.name)
    assert b["api"]==TIP and b["header"]==HEADER
    flags=[("-arch=sm_"+b["arch"] if f.startswith("-arch=sm_") else f) for f in FLAGS]
    assert b["command"]==digest("\n".join(flags))
    assert all(len(b[k])==64 for k in ("compiled","source"))
    return b,manifest(root)[43354]


def inspect(q,z):
    arms=z["nodes"]
    phase=z["phase"]
    old,new=q["old_grid"],q["new_grid"]
    if phase=="fill":
        assert z["changes"]=={"old_more":[old,new,4],"new_fewer":[new,old,4]}
        assert set(arms)==set(FILL)
    else:
        assert phase=="ptr" and q["use_ptr"] and set(arms)==set(PATH)
        assert z["counts"]=={k:[1,1,int(k=="new"),1] for k in PATH}
    assert arms["old"]==arms["aa"]
    keep={}
    for k in FILL if phase=="fill" else PATH:
        events=arms[k]
        op,=[u for u in events if "compute_cuda_kernel" in u.get("kernel","")]
        assert op["kind"]==op["shared"]==op["status"]==0 and op["block"]==[512,1,1]
        gx=grid(int(k[5:]),q["n"]) if k in GROUPS else (new if k in ("old_more","new","stock") else old)
        assert op["grid"]==[gx,1,1]
        code=op["kernel"]
        if phase=="fill":
            assert len(events)==1
            if k in GROUPS:
                assert "g"+k[5:]+"19compute_cuda_kernel" in code
            if k in ("old_more","new_fewer"):
                assert code==arms[k.split("_")[0]][0]["kernel"]
        else:
            assert len(events)>=5
            if k!="stock":
                assert ("after" if k=="new" else "before") in code
            keep[k]=sorted(json.dumps(e,sort_keys=True) for e in events if e!=op)
        yield dict(phase=phase,arm=k,total=len(events),grid=gx,block=512,kernel=code,
                   others=digest(json.dumps(keep.get(k,[]),sort_keys=True)))
    if keep:
        assert all(v==keep["old"] for v in keep.values())


def summarize(t,base,target):
    s=t["samples"]
    a,b=np.asarray(s[base]),np.asarray(s[target])
    v=pair(a,b)
    # Exact sign intervals are the primary criterion here. Retain bootstrap summaries.
    ratio=b/a
    delta=b-a
    return dict(**v,lower=bound(ratio,2),upper=-bound(-ratio,2),
                low_us=bound(delta,2),high_us=-bound(-delta,2),
                strict=bound(ratio,COUNT*2*2),strict_hi=-bound(-ratio,COUNT*2*2),
                above=sum(int(x>1.20) for x in ratio),below=sum(int(x<1/1.1) for x in ratio))


def inspect_case(q,part,r,pos,smoke,records,nodes):
    key=dict(index=q["index"],run=r,pos=pos)
    assert all(all(x[k]==v for k,v in key.items()) for x in part)
    c,f=part[0],part[-1]
    assert c["kind"]=="case" and c["q"]==q and f["kind"]=="finish"
    assert f["elapsed"]>c["transfer"]>0
    assert sorted(c["phases"])==(["fill","ptr"] if q["use_ptr"] else ["fill"])
    i=1
    for phase in c["phases"]:
        arms=FILL if phase=="fill" else PATH
        n=4 if smoke else 5
        z=part[i:i+n]
        i+=n
        assert all(x["phase"]==phase for x in z)
        assert [x["kind"] for x in z]==["quality","setup","quality"]+([] if smoke else ["time"])+["quality"]
        for method,v in zip(("warm","capture","end"),(z[0],z[2],z[-1]),strict=True):
            assert v["data"] is True and v["guards"] is (True if phase=="fill" else None)
            assert v["method"]==method and v["exact"]=={k:True for k in arms}
        nodes.extend(dict(**key,**item) for item in inspect(q,z[1]))
        records.append(dict(**key,phase=phase,checked=3*len(arms),elapsed_case=f["elapsed"],
                            transfer_case=c["transfer"],guards=int(phase=="fill")))
        if smoke:
            continue
        t=z[3]
        s=elapsed(t,arms)
        assert len(t["order"])==ROUNDS and t["wall_s"]>0
        for base,target in CONTRASTS[phase]:
            yield dict(**key,phase=phase,base=base,target=target,**summarize(t,base,target))
    assert i==len(part)-1


def parse(path,r,meta,records,nodes,smoke=False):
    raw=data(path)
    assert raw[0]["seed"]==seed(r)
    z=raw[1]
    assert z["kind"]=="configuration" and (z["pr"],z["run"],z["smoke"])==(43354,r,smoke)
    assert z["bridge"]==meta[0] and z["builds"]==meta[1] and z["pyg"]=="2.7.0"
    cases=sequence(r)
    assert raw[-2]["kind"]=="complete" and raw[-2]["n"]==len(cases)
    parts=by(raw[2:-2],("pos",))
    assert list(parts)==[(j,) for j in range(len(cases))]
    for pos,q in enumerate(cases):
        yield from inspect_case(q,parts[pos,],r,pos,smoke,records,nodes)


def preflight(folder):
    records,nodes=[],[]
    assert not list(parse(folder/"rows-0.jsonl.gz",0,builds(RESULTS),records,nodes,True))
    assert len(records)==COUNT and len(nodes)==1558
    print("CSR preflight",len(records),"settings",sum(x["checked"] for x in records),"exact checks")
