"""Validate the inputs, source, measured mode, calls and paired blocks without CUDA."""
from collections import Counter
from math import isfinite
from pathlib import Path
import json

from .ggml_design import phases
from .ggml_report import elapsed
from .graph_report import by
from .later_grid_plan import ARMS, FRAME, MODULE, RESULTS, draw_id, encoded, plans, schedule, seed, spec
from .stats import data, flatten_hw, lower_rank, pair

FAMILY=len(plans()[2])*2*2*3*2
K=lower_rank(31,FAMILY)
BASES=("old","aa")


def draw(p,r,q,smoke):
    f=FRAME[p]
    if f in "IJ":
        return seed(p,r,smoke)+500_000_000
    if f=="K":
        from .aten_design import draw as fn
    elif f=="L":
        from .lanes_design import draw as fn
    else:
        from .lm_design import draw as fn
    return fn(q,draw_id(r,smoke))


def original(root,p,r):
    f=FRAME[p]
    stem="ort" if f=="J" else str(p)
    x=data(root/MODULE[f]/f"{stem}-{r}.jsonl.gz")
    builds=x[1]["build" if f=="I" else "builds"]
    if f=="J":
        builds=[z for z in builds if int(z["pr"])==p]
    return x[0],builds


def block(t,base):
    s=elapsed(t)
    obs=pair(s[base],s["new"])
    scores=sorted(y/x for x,y in zip(s[base],s["new"],strict=True))
    assert scores[K-1]<=obs["lo"]<=obs["hi"]<=scores[-K]
    return dict(**obs,low=scores[K-1],high=scores[-K],aa=pair(s["old"],s["aa"])["ratio"])


def quality(record):
    if not record["valid"]:
        return False
    for flag in ("intact","metadata","guards","aa_equal","aa_set"):
        if flag in record:
            assert record[flag]
    if "wrong" in record:
        assert not any(record["wrong"].values())
    if "exact" in record:
        assert all(record["exact"].values())
    if "vsref" in record:
        assert not record["pair"]["wrong"] and all(not t["wrong"] for t in record["vsref"].values())
    if "equal" in record:
        assert all(record["equal"].values())
    if "results" in record:
        assert all(s["valid"] for s in record["results"].values())
    if "checks" in record:
        assert all(s["valid"] for checks in record["checks"].values() for s in checks)
    return True


def inspect(records,route,r,smoke):
    tags=records[0]
    p,f=route["pr"],route["frame"]
    q=spec(route)
    assert tags["kind"]=="settings" and tags["record"]==route
    assert tags["settings"]==json.loads(encoded(q))
    assert tags["data_seed"]==draw(p,r,q,smoke)
    phases_here=phases(q) if f=="I" else ("graph","direct")
    for row in records:
        assert (row["index"],row["position"])==(route["index"],tags["position"])
    if f in "KLM":
        case,=[v for v in records if v["kind"]=="case"]
        assert case["params"]==tags["settings"] and case["draw"]==tags["data_seed"]
    checks=[t for t in records if t["kind"] in ("reference","check")]
    valid=bool(checks) and all(quality(t) for t in checks)
    if records[-1]["kind"]=="invalid":
        assert not valid
    else:
        assert records[-1]["kind"]=="finish" and records[-1]["valid"]==valid
    active=[z for z in records if z["kind"]=="time"]
    info=dict(valid=int(valid),n_checks=len(checks),data_seed=tags["data_seed"],position=tags["position"],
              modes=" ".join(z["phase"] for z in active))
    if not valid:
        return info, {}
    setup,=[v for v in records if v["kind"]=="setup"]
    nodes=setup["nodes"]
    if "graph" in phases_here:
        assert sorted(nodes)==sorted(ARMS) and nodes["old"]==nodes["aa"]
        assert all(ns and all(y.get("status",0)==0 for y in ns) for ns in nodes.values())
    else:
        assert not nodes
    info["nodes"]=encoded(nodes)
    stages=[z["stage"] for z in checks if z["kind"]=="check"]
    needed=["initial"]
    if "graph" in phases_here:
        needed.append("captured" if f in "IJ" else "capture")
    if not smoke or f!="J":
        needed.extend(phases_here)
    assert Counter(stages)==Counter(needed),(p,stages,needed)
    assert sum(t["kind"]=="reference" for t in checks)==int(f=="K")
    expected=() if smoke and f!="I" else phases_here
    assert sorted(x["phase"] for x in active)==sorted(expected)
    for t in active:
        index=records.index(t)
        assert records[index+1]["kind"]=="check" and records[index+1]["stage"]==t["phase"]
    return info,{row["phase"]:{a:block(row,a) for a in BASES} for row in active}


def collect(folder,p,r,smoke=False,root=RESULTS):
    raw=data(Path(folder)/f"{p}-{r}.jsonl.gz")
    recorded,reference=original(root,p,r)
    for key in ("packages","python","cuda","nvcc","driver","gpu"):
        assert raw[0][key]==recorded[key],(p,key)
    args,done=raw[1],raw[-2]
    assert args["kind"]=="configuration" and args["builds"]==reference
    assert args["smoke"]==smoke and raw[0]["seed"]==seed(p,r,smoke)
    assert all((v["pr"],v["run"],v["frame"])==(p,r,FRAME[p]) for v in raw[1:-2])
    assert all(not s["other"] for s in flatten_hw(raw))
    order=schedule(p,r,smoke)
    assert done["kind"]=="complete" and done["n"]==args["n"]==len(order)
    sets=by(raw[2:-2],("index",))
    assert list(sets)==[(v["index"],) for v in order]
    checks,timings=[],[]
    for j,t in enumerate(order):
        idx=t["index"]
        info,values=inspect(sets[idx,],t,r,smoke)
        assert info["position"]==j
        checks.append(dict(**t,run=r,**info))
        for phase,results in values.items():
            for a,v in results.items():
                timings.append(dict(frame=FRAME[p],pr=p,index=idx,run=r,mode=phase,base=a,**v))
    assert done["failures"]==[v["index"] for v in checks if not v["valid"]]
    assert len({v["data_seed"] for v in checks})==1
    return checks,timings


if __name__=="__main__":
    from argparse import ArgumentParser
    parser=ArgumentParser()
    parser.add_argument("--smoke",type=Path)
    parser.add_argument("--pr",type=int,choices=sorted(FRAME),nargs="+")
    parser.add_argument("--run",type=int,choices=(0,1,2),nargs="+")
    args=parser.parse_args()
    for p in args.pr or FRAME:
        for r in args.run or ([0] if args.smoke else [0,1,2]):
            c,t=collect(args.smoke or RESULTS/"later_grid",p,r,bool(args.smoke))
            print(p,r,len(c),"settings",sum(x["n_checks"] for x in c),"checks",
                  sum(1-x["valid"] for x in c),"invalid")
