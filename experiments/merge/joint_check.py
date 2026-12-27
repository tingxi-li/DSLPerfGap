"""K4. Reconcile the two input sources, kernel symbols, node edits and A/A."""
import json

import numpy as np

from .aten_check import identify,manifest
from .aten_frame import digest
from .build import HERE
from .graph_report import by
from .joint_design import ARMS,K,LG,ORIGINAL,PAIRS,PHASES,PT,draw,order,seed,verify
from .stats import bound,data,pair

FAMILY=len(PAIRS)*127*len(PHASES)*2*2


def dispatch(q,row,records,key):
    assert row["kind"]=="setup" and sorted(row["phases"])==sorted(PHASES)
    nodes=row["nodes"]
    edits=row["edits"]
    assert set(nodes)==set(ARMS) and set(edits)==set(PT[3:])
    assert nodes["old"]==nodes["aa"] and nodes["l_old"]==nodes["l_aa"]
    for side in ("old","new"):
        identify(q,side,nodes[side])
    for a in PT:
        target=512 if a in ("old","aa") else (q["bx"] if a=="new" else int(a[1:]))
        cmd=nodes[a]
        mom,=[j for j,n in enumerate(cmd) if "RowwiseMomentsCUDAKernel" in n.get("kernel","")]
        obs=cmd[mom]
        assert obs["grid"]==[q["rows"],1,1] and obs["block"]==[target,1,1]
        if a in edits:
            t=edits[a]
            assert t==dict(native=q["bx"],chosen=target,checked_arguments=5,ordinal=mom)
            base=nodes["new"]
            expected=[dict(n,block=[target,1,1]) if i==mom else n for i,n in enumerate(base)]
            assert cmd==expected
        records.append(dict(**key,arm=a,bx=target,edited=int(a in edits),nodes=len(cmd),
                            kernel=obs["kernel"],launch=digest(json.dumps(cmd,sort_keys=True))))
    tr=row["triton"]
    assert set(tr)==set(LG) and tr["l_old"]==tr["l_aa"]
    active="l_base" if q["shift"]<=0 else "l_double"
    assert nodes["l_new"]==nodes[active] and tr["l_new"]==tr[active]
    for a in LG:
        t=tr[a]
        tile=q["boundary"]*({"l_base":1,"l_double":2}.get(a,1+int(q["shift"]>0)))
        assert t["block"]==tile and t["warps"]==4 and len(t["cubin"])==64
        cmd=nodes[a]
        obs,=[v for v in cmd if "group_norm_forward_kernel" in v.get("kernel","")]
        assert obs["grid"]==[q["m"],q["groups"],1] and obs["block"]==[128,1,1]
        records.append(dict(**key,arm=a,bx=128,edited=int(a in LG[3:]),nodes=len(cmd),
                            kernel=obs["kernel"],launch=digest(json.dumps(cmd,sort_keys=True)),**t))


def validate_reference(q,ref,rows,key):
    assert ref["kind"]=="reference" and set(ref["checks"])==set(ARMS)
    assert ref["control"]=={"aa":True,"l_aa":True,"b"+str(q["bx"]):True,
                             ("l_base" if q["shift"]<=0 else "l_double"):True}
    valid={}
    for a,seq in ref["checks"].items():
        assert len(seq)==3
        valid[a]=True
        for j,t in enumerate(seq):
            assert t["total"]==(q["rows"] if j else q["size"]) and t["ymod"]==0
            assert t["valid"]==(t["finite"] and t["bad"]==0)
            if t["finite"]:
                assert (t["max_fraction"]<=1)==t["valid"]
            valid[a]&=t["valid"]
            rows.append(dict(**key,arm=a,output=j,**t))
    assert valid==ref["passed"]
    return valid


def preexisting(root,r):
    cfg=data(root/"group"/f"group-{r}.jsonl.gz")[1]
    assert cfg["kind"]=="configuration" and not cfg["smoke"]
    inputs={v["index"]:v for v in data(root/"aten"/f"{K}-{r}.jsonl.gz")
            if v["kind"]=="case" and v["index"] in ORIGINAL}
    assert set(inputs)==set(ORIGINAL)
    return cfg,inputs


def parse(file,r,root,records,checks,nodes,smoke=False):
    old,inputs=preexisting(root,r)
    art=manifest(root)[K]
    raw=data(file)
    assert raw[0]["seed"]==seed(r)
    for f in ("joint.py","joint_design.py","joint_block.py","joint_grid.csv","JOINT.md",
              "aten.py","group.py","driver_graph.py"):
        assert raw[0]["digest"][f]==digest((HERE/f).read_bytes())
    cfg=raw[1]
    assert cfg["kind"]=="configuration" and cfg["run"]==r and cfg["smoke"]==smoke
    assert all(cfg[k]==old[k] for k in ("hashes","before","after"))
    assert cfg["builds"]==art and cfg["eps"]==1e-5
    groups=by(raw[2:-2],("position",))
    assert list(groups)==[(i,) for i in range(len(verify()))]
    shared={}
    failed=[]
    for i,q in enumerate(order(r)):
        key=dict(index=q["index"],run=r)
        items=groups[i,]
        assert all(all(v[k]==value for k,value in key.items()) for v in items)
        x,setup,ref,c0=items[:4]
        finish=items[-1]
        assert x["kind"]=="case" and x["params"]==q and x["draw"]==draw(q,r)
        assert len(x["source"])==3 and all(len(v)==64 for v in [x["full"],*x["source"]])
        entry=(x["draw"],x["full"],*x["source"][1:])
        assert shared.setdefault(q["series"],entry)==entry
        if q["parent"]>=0:
            src=inputs[q["parent"]]
            assert x["source"]==src["hashes"] and x["draw"]==src["draw"]
        dispatch(q,setup,nodes,key)
        ok=validate_reference(q,ref,checks,key)
        bad=[a for a in ARMS if not ok[a]]
        if bad:
            failed.append(q["index"])
        assert finish["kind"]=="finish" and finish["bad"]==bad
        records.append(dict(**key,stage=q["stage"],source=x["source"][0],full=x["full"],
                            weight=x["source"][1],bias=x["source"][2],source_id=q["series"],
                            parent=q["parent"],valid=int(not bad),bad=" ".join(bad),seconds=finish["elapsed"]))
        phases=setup["phases"]
        observed=[t for t in items if t["kind"]=="check"]
        assert [t["stage"] for t in observed]==["capture",*phases]
        assert all(t["intact"] and t["exact"]==dict.fromkeys(ARMS,True) for t in observed)
        times=[t for t in items if t["kind"]=="time"]
        assert len(items)==7+len(times) and [t["phase"] for t in times]==([] if smoke else phases)
        for t in times:
            phase=t["phase"]
            vals=t["samples"]
            assert t["prep"]==phase and t["inner"]==PHASES[phase]
            assert len(t["order"])==31 and all(sorted(v)==sorted(ARMS) for v in t["order"])
            assert set(vals)==set(ARMS) and all(len(v)==31 and min(v)>0 for v in vals.values())
            bb="b"+str(q["bx"])
            tile="l_base" if q["shift"]<=0 else "l_double"
            aa={}
            for group,j,k,a,b in (("torch","old","aa","new",bb),("liger","l_old","l_aa","l_new",tile)):
                tests=[pair(vals[v],vals[w]) for v,w in ((j,k),(a,b))]
                aa[group]=dict(aa=tests[0]["ratio"],sham=tests[1]["ratio"],
                               stable=int(all(1/1.05<=z["ratio"]<=1.05 or abs(z["delta"])<2
                                              for z in tests)))
            for a,b in PAIRS:
                g="torch" if a in PT else "liger"
                left,right=np.array(vals[a]),np.array(vals[b])
                yield dict(**key,phase=phase,repo=g,before=a,after=b,valid=int(ok[a] and ok[b]),
                           **pair(left,right),**aa[g],strict_lo=bound(right/left,FAMILY),
                           speedup_lo=bound(left/right,FAMILY))
    assert raw[-2]["kind"]=="complete" and raw[-2]["n"]==len(groups) and raw[-2]["failures"]==failed
