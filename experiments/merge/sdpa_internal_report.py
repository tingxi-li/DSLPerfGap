"""Read K3d native graphs, validating bypass and triggered assignments separately."""
from argparse import ArgumentParser
import json
from pathlib import Path

from experiments.pilot.assets import CORPUS,HASHES
from .aten_frame import digest
from .build import HERE, RESULTS
from .graph_report import ROOT,by
from .score_path_assets import definition
from .score_path_check import builds,quality
from .score_path_design import LIMITS,TEXT,documents
from .score_path_report import estimate
from .sdpa_internal_design import (ARMS,BLOCKS,MODEL,contrasts,grid,order,seed,requests_order,signature)
from .stats import data,pair,write_csv


def inspect_plans(q,v,r):
    plans=v["plans"]
    trace=v["trace"]
    assert set(plans)==set(trace)==set(ARMS)
    for h in TEXT:
        assert plans[h+"_old"]==plans[h+"_aa"]
    for arm,m in plans.items():
        t=trace[arm]
        stats=signature(q,arm,t,m,plans["stock"])
        yield dict(**(q|t),arm=arm,run=r,**stats,nodes=m["nodes"],other=m["other"],
                   routes=json.dumps(m["routes"],sort_keys=True),geometry=json.dumps(m["geometry"],sort_keys=True),
                   allocated=v["allocated"])


def validate(t,begin,end,hits):
    assert begin["kind"]=="quality" and end["kind"]=="check"
    for v in (begin["before"],end["after"]):
        assert set(v)==set(ARMS) and all(v.values())
    tests=begin["checks"]
    assert set(tests)==set(end["accepted"])==set(ARMS)
    for h in TEXT:
        assert tests[h+"_old"]==tests[h+"_aa"]
    for arm,v in tests.items():
        row=dict(**t,arm=arm,output=v["hash"])
        for side in ("old","stock","native"):
            quality(v[side],t["dtype"])
            for k,x in v[side].items():
                row[side+"_"+k]=int(x) if isinstance(x,bool) else x
        if not t["expand"]:
            assert v["native"]==v["stock"]
        if not hits or arm=="stock":
            assert v["stock"]["exact"] and v["hash"]==tests["stock"]["hash"]
        if arm=="stock" or arm.endswith(("_old","_aa")):
            assert v["old"]["exact"]
        valid=v["old"]["valid"] and v["stock"]["valid"]
        assert end["accepted"][arm]==valid
        yield dict(**row,valid=int(valid),strict=int(v["old"]["strict"] and v["stock"]["strict"]),
                   argmax=int(v["old"]["prediction"] and v["stock"]["prediction"]))


def timers(tag,s,inspected):
    assert s["kind"]=="time" and s["phase"]=="full" and s["inner"]==1 and not s["prep"]
    x=s["samples"]
    assert set(x)==set(ARMS) and len(s["order"])==BLOCKS
    assert all(sorted(a)==sorted(ARMS) for a in s["order"])
    assert all(len(t)==BLOCKS and min(t)>0 for t in x.values())
    lookup={v["arm"]:v for v in inspected}
    for base,arm,p in contrasts():
        aa=pair(x[base[0]+"_old"],x[base[0]+"_aa"])
        a,b=lookup[base],lookup[arm]
        yield dict(**tag,base=base,arm=arm,pr=p,valid=int(a["valid"] and b["valid"]),
                   strict=int(a["strict"] and b["strict"]),argmax=int(a["argmax"] and b["argmax"]),
                   aa=aa["ratio"],aa_delta=aa["delta"],**pair(x[base],x[arm]))


def parse(path,libs,r,smoke=False):
    z=data(path)
    assert z[0]["seed"]==seed(r)
    for f in ("sdpa_internal.py","sdpa_internal_design.py","SDPA_INTERNAL.md","score_path.py",
              "score_path_call.py","score_path_design.py","score_path_assets.py","soft.py","driver_graph.py"):
        assert z[0]["digest"][f]==digest((HERE/f).read_bytes())
    c=z[1]
    assert c["kind"]=="configuration" and (c["model"],c["run"],c["smoke"])==(MODEL,r,smoke)
    assert c["builds"]==libs and c["definition"]==definition(MODEL)
    assert c["corpus"]==list(CORPUS) and c["archive"]==HASHES["data.zip"]
    assert c["packages"]["transformers"]=="4.55.4" and len(c["sdpa"])==64
    assert c["limits"]=={key:list(v) for key,v in LIMITS.items()}
    assert z[-2]["kind"]=="complete" and z[-2]["cases"]==len(grid())
    sections=by(z[2:-2],("position",))
    assert list(sections)==[(i,) for i in range(len(grid()))]
    docs=documents()
    records,plans,checks,runs=[],[],[],[]
    fail=0
    for pos,q in enumerate(order(r)):
        group=sections[pos,]
        assert all((v["model"],v["index"],v["run"])==(MODEL,q["index"],r) for v in group)
        indices=requests_order(r,q["index"])[:1 if smoke else 3]
        assert group[0]["kind"]=="case" and group[0]["q"]==q and group[0]["order"]==indices
        assert group[1]["kind"]=="setup" and group[-1]["kind"]=="end"
        nodes=list(inspect_plans(q,group[1],r))
        plans.extend(nodes)
        hits=nodes[0]["hits"]
        batches=by(group[2:-1],("request",))
        assert list(batches)==[(i,) for i in indices]
        subtotal=0
        for i in indices:
            part=batches[i,]
            assert len(part)==(4 if smoke else 5)
            u,end=part[0],part[-1]
            doc=docs[r,i]
            assert u["kind"]=="request" and u["doc"]==doc["doc"] and u["document"]==doc[MODEL]
            assert all(len(u[f])==64 for f in ("hash","ids","prefix"))
            assert (u["prefix"]==digest(b""))==(q["prefix"]==0)
            assert end["kind"]=="finish" and end["intact"]
            tag=dict(**q,hits=hits,doc=u["doc"],run=r,request=i)
            inspected=list(validate(tag,part[1],part[-2],hits))
            bad=sum(not v["valid"] for v in inspected)
            assert bad==end["failures"]
            subtotal+=bad
            records.append(dict(**tag,ids=u["ids"],prefix_hash=u["prefix"],token_hash=u["hash"],
                                seconds=group[-1]["elapsed"],failures=bad,sdpa=c["sdpa"],
                                **{"digest_"+k:v for k,v in c["metadata"].items()}))
            checks.extend(inspected)
            if not smoke:
                runs.extend(timers(tag,part[2],inspected))
        assert subtotal==group[-1]["failures"]
        fail+=subtotal
    assert fail==z[-2]["failures"]
    return dict(records=records,nodes=plans,checks=checks,runs=runs)


def merge(data):
    for _,x in by(data["records"],("run","request","n")).items():
        assert len({v["token_hash"] for v in x})==1
    for _,x in by(data["records"],("run","request","n","q")).items():
        assert len({v["ids"] for v in x})==1
    assert len({v["sdpa"] for v in data["records"]})==1
    for _,x in by(data["nodes"],("index","arm")).items():
        assert sorted(v["run"] for v in x)==[0,1,2]
        assert len({(v["hits"],v["geometry"],v["nodes"]) for v in x})==1
    for (i,p,b,a),x in sorted(by(data["runs"],("index","pr","base","arm")).items()):
        assert len({v["hits"] for v in x})==1
        yield dict(**grid()[i],pr=p,base=b,arm=a,hits=x[0]["hits"],**estimate(x))


def main(root=RESULTS,dest=ROOT):
    libs=builds(root)
    series=[parse(root/"sdpa_internal"/f"{MODEL}-{r}.jsonl.gz",libs,r) for r in range(3)]
    data={k:[v for part in series for v in part[k]] for k in series[0]}
    assert len(data["records"])==9*len(grid())
    assert len(data["checks"])==3*len(data["nodes"])==9*len(grid())*len(ARMS)
    data["cells"]=list(merge(data))
    assert len(data["cells"])==len(grid())*len(list(contrasts()))
    for k,t in data.items():
        write_csv(dest/f"sdpa_internal_{k}.csv",t)
    print("K3d",len(data["cells"]),"contrasts",sum(v["eligible"] for v in data["cells"]),"valid",
          sum(v["hits"]>0 for v in data["records"]),"requests exposed")
    for x in data["cells"]:
        if x["hits"] and x["base"].endswith("_old") and x["arm"].endswith("_new"):
            print(x["pr"],x["index"],x["n"],x["q"],x["valid"],round(x["ratio"],4))


if __name__=="__main__":
    parser=ArgumentParser()
    parser.add_argument("--smoke",type=Path)
    args=parser.parse_args()
    if args.smoke:
        part=parse(args.smoke/f"{MODEL}-0.jsonl.gz",builds(RESULTS),0,True)
        assert not part["runs"]
        print("Preflight",len(part["records"]),len(part["checks"]),
              sum(not v["valid"] for v in part["checks"]),"out",
              sorted(v["index"] for v in part["records"] if v["hits"]),"exposed")
    else:
        main()
