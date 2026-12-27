"""K3b. Audit every model arm, graph route, output and paired timing block."""
import json
from math import isfinite

from experiments.pilot.assets import CORPUS,HASHES
from .aten_frame import digest
from .build import HERE
from .graph_report import by
from .score_path_assets import definition
from .score_path_design import (FULL,LOCAL,LIMITS,PHASES,BLOCKS,TEXT,compare,documents,
                                expected,grid,order,request_order,seed)
from .soft_check import L1,manifest
from .stats import data,pair


def builds(root):
    return {str(p):v for p,v in manifest(root).items()}


def plans(tag,setup):
    q=tag
    trace=setup["trace"]
    assert set(trace)==set(FULL) and set(setup["plans"])==set(PHASES)
    for arm,z in trace.items():
        default=arm.startswith("default")
        assert z["softmax"]==(0 if default else q["layers"])
        assert z["sdpa"]==(q["layers"] if default else 0)
    for ph,arms in setup["plans"].items():
        full=ph=="full"
        assert set(arms)==set(FULL if full else LOCAL)
        for h in TEXT:
            assert arms[h+"_old"]==arms[h+"_aa"]
        for a,m in arms.items():
            base=a[0]+"_old" if a in FULL[:-3] else ("default" if a.startswith("default") else a)
            assert m["missing"]==0 and m["nodes"]>0 and len(m["other"])==64
            routes=m["routes"]
            assert sum(routes.values())==sum(m["geometry"].values())
            if a in FULL[:-3]:
                assert routes==expected(a,q,full)
            if not full:
                assert sum(routes.values())==1
            yield dict(**tag,phase=ph,arm=a,allocated=setup["allocated"],nodes=m["nodes"],
                       softmax=sum(routes.values()),explicit=trace[a]["softmax"] if full else 1,
                       sdpa=trace[a]["sdpa"] if full else 0,other=m["other"],
                       bypass=int(a.startswith("default") and not routes),
                       same_other=int(m["other"]==arms[base]["other"]),
                       geometry=json.dumps(m["geometry"],sort_keys=True),
                       **{k:routes.get(k,0) for k in ("persistent","general","register","shared")})


def quality(t,dtype):
    norm,_,_=LIMITS[dtype]
    if t["finite"]:
        assert all(isfinite(t[k]) and t[k]>=0 for k in ("max_abs","fraction","relative"))
        assert isfinite(t["kl"]) and t["kl"]>=-1e-9
        if t["exact"]:
            assert t["max_abs"]==t["relative"]==0 and t["prediction"]
    assert t["valid"]==(t["finite"] and t["relative"]<=norm and t["fraction"]<=1)
    assert t["strict"]==(t["finite"] and t["relative"]<=norm/2 and t["fraction"]<=.5)


def validate(q,row,end,results):
    phase=row["phase"]
    assert row["kind"]=="quality" and end["kind"]=="check" and end["phase"]==phase
    arms=FULL if phase=="full" else LOCAL
    for item in (row["before"],row["checks"],end["after"],end["accepted"]):
        assert set(item)==set(arms)
    assert all(row["before"].values()) and all(end["after"].values())
    assert end["valid"]==all(end["accepted"].values())
    for arm,v in row["checks"].items():
        out=dict(**q,phase=phase,arm=arm)
        if phase=="full":
            assert len(v["hash"])==64
            for name,label in (("old","old"),("stock","stock"),("native","sdpa")):
                quality(v[name],q["dtype"])
                for k,x in v[name].items():
                    out[label+"_"+k]=int(x) if isinstance(x,bool) else x
            default=arm.startswith("default")
            valid=v["old"]["valid"] and (default or v["stock"]["valid"])
            stringent=v["old"]["strict"] and (default or v["stock"]["strict"])
            pred=v["old"]["prediction"] and (default or v["stock"]["prediction"])
            out.update(output=v["hash"],strict=int(stringent),argmax=int(pred))
            if arm in ("a_old","b_old","a_aa","b_aa","default","default_new"):
                assert v["old"]["exact"]
        else:
            dt="fp32" if phase=="kernel" else q["dtype"]
            assert v["shape"]==[1,q["heads"],q["q"],q["n"]]
            assert v["total"]==q["rows"]*q["n"]
            assert v["dtype"]=="torch."+("float32" if dt=="fp32" else "bfloat16")
            valid=v["finite"] and v["bad"]==0 and v["l1"]<=L1[dt]
            assert v["valid"]==valid
            out.update(l1=v["l1"],max_abs=v["max_abs"],bad=v["bad"],strict=int(valid),argmax=1)
        assert end["accepted"][arm]==valid
        out["valid"]=int(valid)
        results.append(out)
    if phase=="full":
        c=row["checks"]
        for x,y in (("default","default_new"),("a_old","a_aa"),("b_old","b_aa")):
            assert c[x]["hash"]==c[y]["hash"]


def timers(tag,s,qualities):
    ph=s["phase"]
    samples=s["samples"]
    names=FULL if ph=="full" else LOCAL
    assert s["kind"]=="time" and not s["prep"] and s["inner"]==1
    assert len(s["order"])==BLOCKS[ph] and set(samples)==set(names)
    assert all(len(x)==BLOCKS[ph] and min(x)>0 for x in samples.values())
    assert all(sorted(x)==sorted(names) for x in s["order"])
    ok={v["arm"]:v for v in qualities}
    for left,right in compare(ph):
        a,b=ok[left],ok[right]
        aa=pair(samples[left[0]+"_old"],samples[left[0]+"_aa"]) if left[0] in TEXT else pair(
            samples["default"],samples["default_new"])
        z=dict(**tag,phase=ph,base=left,arm=right,pr=TEXT.get(left[0],"sdpa"),
               valid=int(a["valid"] and b["valid"]),strict=int(a["strict"] and b["strict"]),
               argmax=int(a["argmax"] and b["argmax"]),aa=aa["ratio"],aa_delta=aa["delta"],
               **pair(samples[left],samples[right]))
        if right=="stock":
            z.update(valid=b["sdpa_valid"],strict=b["sdpa_strict"],argmax=b["sdpa_prediction"])
        yield z


def parse(file,k,r,libs,graphs,checks,records,smoke=False,*,grid=grid,order=order,seed=seed):
    z=data(file)
    assert z[0]["seed"]==seed(k,r)
    for f in ("SCORE_PATH.md","score_path_models.csv","score_path_docs.csv","score_path.py",
              "score_path_design.py","score_path_call.py","score_path_assets.py","soft.py","driver_graph.py"):
        assert z[0]["digest"][f]==digest((HERE/f).read_bytes())
    c=z[1]
    assert c["kind"]=="configuration" and (c["model"],c["run"],c["smoke"])==(k,r,smoke)
    assert c["builds"]==libs and c["definition"]==definition(k)
    assert c["corpus"]==list(CORPUS) and c["archive"]==HASHES["data.zip"]
    assert c["packages"]["transformers"]=="4.55.4" and all(len(v)==64 for v in c["metadata"].values())
    assert c["limits"]=={key:list(v) for key,v in LIMITS.items()}
    assert z[-2]["kind"]=="complete" and z[-2]["cases"]==len(grid(k))
    sections=by(z[2:-2],("position",))
    assert list(sections)==[(i,) for i in range(len(grid(k)))]
    docs=documents()
    total=0
    for pos,q in enumerate(order(k,r)):
        batch=sections[pos,]
        tag=dict(**q,run=r)
        assert all((v["index"],v["model"],v["run"])==(q["index"],k,r) for v in batch)
        assert batch[0]["kind"]=="case" and batch[0]["q"]==q
        indices=request_order(k,r,q["index"])
        if smoke:
            indices=indices[:1]
        assert batch[0]["order"]==indices
        assert batch[1]["kind"]=="setup"
        graphs.extend(plans(tag,batch[1]))
        assert batch[-1]["kind"]=="end"
        chunks=by(batch[2:-1],("request",))
        assert list(chunks)==[(i,) for i in indices]
        fail=0
        for j in indices:
            part=chunks[j,]
            nt=2 if smoke else 3
            assert len(part)==3+nt*len(PHASES)
            u,x,y=part[0],part[1],part[-1]
            doc=docs[r,j]
            assert u["kind"]=="request" and u["doc"]==doc["doc"] and u["document"]==doc[k]
            assert x["kind"]=="inputs" and sorted(x["phases"])==sorted(PHASES)
            assert all(len(x[t])==64 for t in ("ids","prefix","actual","fp32"))
            assert (x["prefix"]==digest(b""))==(q["prefix"]==0)
            assert y["kind"]=="finish" and y["intact"]
            mark=dict(**tag,request=j,doc=u["doc"])
            records.append(dict(**mark,position=pos,token_hash=u["hash"],ids=x["ids"],prefix_hash=x["prefix"],
                                actual=x["actual"],fp32=x["fp32"],seconds=batch[-1]["elapsed"],
                                failures=y["failures"],model_sha=c["metadata"]["model"],eager=c["metadata"]["source"]))
            invalid=0
            for i,ph in enumerate(x["phases"]):
                a=2+i*nt
                begin,end=part[a],part[a+nt-1]
                assert begin["phase"]==end["phase"]==ph
                subset=[]
                validate(mark,begin,end,subset)
                invalid+=sum(not v["valid"] for v in subset)
                checks.extend(subset)
                if not smoke:
                    assert part[a+1]["phase"]==ph
                    yield from timers(mark,part[a+1],subset)
            assert y["failures"]==invalid
            fail+=invalid
        assert batch[-1]["failures"]==fail
        total+=fail
    assert z[-2]["failures"]==total
