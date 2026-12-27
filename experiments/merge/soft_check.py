"""K3a. Validate binary identity, arm definitions and every observed launch."""
import json

import numpy as np

from .aten_check import manifest as parents
from .aten_frame import digest
from .build import HERE,RESULTS
from .design import read
from .graph_report import by
from .soft_build import FIRST,NEXT,MANIFEST,PROGRAMS,SECTIONS,symbol
from .soft_design import ARMS,ITEMSIZE,PAIRS,PHASES,draw,grid,path,seed,sequence,verify
from .stats import bound,data,pair

L1={"fp32":.00002,"fp16":.002,"bf16":.01}
FAMILY=sum(len(grid(p))*len(PAIRS[p]) for p in ARMS)*len(PHASES)*2*2


def manifest(root):
    assert len(verify())==260
    base=parents(root)
    sections=read(root/SECTIONS)
    libs=read(root/MANIFEST)
    assert [(int(x["pr"]),x["side"]) for x in libs]==list(PROGRAMS)
    assert len(sections)==sum(int(v["sections"]) for v in libs)
    groups=by(sections,("pr","side"))
    for v in libs:
        p,s=int(v["pr"]),v["side"]
        b,=[j for j in base[p] if j["side"]==s]
        assert all(b[k]==v[k] for k in ("command","api","arch"))
        assert b["compiled"]==v["parent"] and b["adapted"]==v["before"]
        assert v["symbol"]==symbol(p,s) and v["compiled"]!=v["parent"]
        pieces=groups[str(p),s]
        assert len(pieces)==int(v["sections"])==len({x["section"] for x in pieces})
        assert all(x["old_hash"]==x["adapted_hash"] and len(x["old_hash"])==64 for x in pieces)
        serial=[(x["section"],int(x["length"]),x["old_hash"]) for x in pieces]
        assert serial==sorted(serial) and digest(json.dumps(serial))==v["digest"]
    return {p:base[p]+[j for j in libs if int(j["pr"])==p] for p in ARMS}


def identify(q,a,commands):
    t,=commands
    assert t["kind"]==t["status"]==0
    p=q["pr"]
    plan,b,sm=path(p,a,q["n"],q["dtype"],q["xoff"])
    assert q[a]==f"{plan}/{b}/{sm}"
    name=t["kernel"]
    if plan=="persistent":
        assert "softmax_warp_forward" in name
    else:
        label={"general":"cunn_SoftMaxForwardI","shared":"cunn_SoftMaxForwardSmemI","register":"cunn_SoftMaxForwardRegI"}
        assert label[plan] in name
        assert t["grid"]==[q["m"],1,1] and t["block"]==[b,1,1] and t["shared"]==sm,(q,a,t)
    return plan,t


def parse(file,p,r,libs,sections,records,checks,nodes,smoke=False):
    z=data(file)
    assert z[0]["seed"]==seed(p,r)
    for k in ("soft.py","soft_build.py","soft_design.py","soft_grid.csv","SOFT.md","driver_graph.py"):
        assert z[0]["digest"][k]==digest((HERE/k).read_bytes())
    log=z[1]
    assert log["kind"]=="configuration" and (log["pr"],log["run"],log["smoke"])==(p,r,smoke)
    assert log["builds"]==libs[p] and log["l1"]==L1 and log["sections"]==sections
    assert z[-2]["kind"]=="complete" and z[-2]["n"]==len(grid(p))
    cases=by(z[2:-2],("position",))
    assert list(cases)==[(i,) for i in range(len(grid(p)))]
    failures=[]
    for i,q in enumerate(sequence(p,r)):
        part=cases[i,]
        key=dict(pr=p,run=r,index=q["index"])
        assert all(all(t[k]==v for k,v in key.items()) for t in part)
        x,ref,finish=part[0],part[1],part[-1]
        assert x["kind"]=="case" and x["params"]==q and x["draw"]==draw(q,r)
        assert x["xmod"]==q["xoff"]*ITEMSIZE[q["dtype"]] and len(x["source"])==64
        assert ref["kind"]=="reference" and set(ref["checks"])==set(ARMS[p])
        for a,v in ref["checks"].items():
            assert v["shape"]==[q["m"],q["n"]] and v["total"]==q["m"]*q["n"] and v["ymod"]==0
            assert v["valid"]==(v["finite"] and v["bad"]==0 and v["l1"]<=L1[q["dtype"]])
            checks.append(dict(**key,arm=a,valid=int(v["valid"]),l1=v["l1"],max_abs=v["max_abs"],bad=v["bad"]))
        assert ref["valid"]==(ref["control"] and all(v["valid"] for v in ref["checks"].values()))
        ck=[t for t in part if t["kind"]=="check"]
        assert ck and ck[0]["stage"]=="initial"
        for row in ck:
            assert set(row["exact"])==set(ARMS[p])
            assert row["valid"]==(row["intact"] and all(row["exact"].values()))
        valid=ref["valid"] and all(v["valid"] for v in ck)
        assert finish["kind"]=="finish" and finish["valid"]==valid
        if not valid:
            failures.append(q["index"])
        records.append(dict(**key,m=q["m"],n=q["n"],dtype=q["dtype"],xmod=x["xmod"],draw=x["draw"],
                            valid=int(valid),control=int(ref["control"]),source=x["source"],seconds=finish["elapsed"]))
        times={v["phase"]:v for v in part if v["kind"]=="time"}
        if ref["valid"] and ck[0]["valid"]:
            setup=part[3]
            assert setup["kind"]=="setup" and set(setup["nodes"])==set(ARMS[p])
            assert sorted(setup["phases"])==sorted(PHASES)
            cmd=setup["nodes"]
            assert cmd["old"]==cmd["aa"]
            if valid:
                assert [t["stage"] for t in ck]==["initial","capture",*setup["phases"]]
                assert list(times)==([] if smoke else setup["phases"]) and len(part)==4+len(ck)+len(times)
            for a in ARMS[p]:
                plan,t=identify(q,a,cmd[a])
                if a in ("o0","n0"):
                    base,=cmd["old" if a=="o0" else "new"]
                    assert all(t[k]==base[k] for k in ("grid","block","shared"))
                nodes.append(dict(**key,arm=a,plan=plan,bx=t["block"][0],gx=t["grid"][0],shared=t["shared"],
                                  launch=json.dumps(t,sort_keys=True)))
        else:
            assert len(part)==4 and not times
        if smoke:
            assert not times
            continue
        for phase in PHASES:
            t=times.get(phase)
            if t:
                assert t["prep"]==phase and t["inner"]==1 and len(t["order"])==31
                assert all(sorted(v)==sorted(ARMS[p]) for v in t["order"])
                values=t["samples"]
                assert set(values)==set(ARMS[p]) and all(len(v)==31 and min(v)>0 for v in values.values())
                aa=pair(values["old"],values["aa"])
            for u,v in PAIRS[p]:
                item=dict(**key,phase=phase,before=u,after=v,valid=int(valid))
                if t:
                    ratio=np.array(values[v])/np.array(values[u])
                    item.update(**pair(values[u],values[v]),aa=aa["ratio"],aa_us=aa["delta"],
                                stable=int(1/1.05<=aa["ratio"]<=1.05 or abs(aa["delta"])<2),
                                simultaneous_lo=bound(ratio,FAMILY),simultaneous_hi=1/bound(1/ratio,FAMILY))
                yield item
    assert failures==z[-2]["failures"]


def preflight(folder,prs=tuple(ARMS)):
    builds=manifest(RESULTS)
    sections=digest((RESULTS/SECTIONS).read_bytes())
    for p in prs:
        cases,checks,nodes=[],[],[]
        assert not list(parse(folder/f"{p}-0.jsonl.gz",p,0,builds,sections,cases,checks,nodes,True))
        print("Checked",p,len(cases),len(checks),len(nodes),"invalid",[v["index"] for v in cases if not v["valid"]])
