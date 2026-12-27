"""R. Audit the original prompt split, allocator records, traced calls and all assignments."""
from math import isfinite
from statistics import median

from .design import read
from .dispatch_trace_design import (ARMS,BLOCKS,FAMILIES,PHASES,PR,SWEEPS,count,design,order,
                                    seed,source_width,tokens)
from .dispatch_trace_source import check
from .graph_report import by
from .lm_extract import LEDGER
from .stats import data


def allocation(z,q,ph):
    n=tokens(q,ph)
    size=8*(n*q["top"]+2*q["experts"])
    assert z["returned"]==size and z["layer"] in (0,q["layers"]-1)
    out=dict(arm=z["arm"],layer=z["layer"],returned=size)
    for field,values in z["byte_counts"].items():
        assert field in ("allocated_bytes","requested_bytes")
        assert values["start"]>0 and values["allocated"]>=values["peak"]>=values["kept"]>=size
        prefix=field.split("_")[0]
        for key in ("allocated","peak","kept"):
            out[prefix+"_"+key]=values[key]
        out[prefix+"_temporary"]=values["peak"]-values["kept"]
    assert out["allocated_kept"]>=out["requested_kept"]
    return out


def launches(q,ph,nodes):
    assert set(nodes)==set(ARMS) and nodes["old"]==nodes["aa"]
    total=q["layers"]
    n=tokens(q,ph)
    for k in ARMS:
        groups=nodes[k]
        assert all(x["count"]>0 for x in groups)
        kernels=[x for x in groups if x["node"]["kind"]==0]
        def pick(keyword):
            found=[z for z in kernels if keyword in z["node"]["kernel"]]
            assert sum(u["count"] for u in found)==total
            assert all(v["node"]["status"]==0 for v in found)
            return found
        old=k in ("old","aa")
        if old:
            width=None
            grid=n
            pairs=pick("_get_exp_mask_kernel")+pick("_get_start_end_kernel")
        else:
            width=source_width(q,ph,k)
            grid=(n*q["top"]+width-1)//width
            pairs=pick("_sorted_idx_phase1_kernel")+pick("_sorted_idx_phase2_kernel")
        assert all(z["node"]["grid"]==[grid,1,1] for z in pairs)
        yield dict(arm=k,width=width,grid=grid,kernels=sum(z["count"] for z in kernels),
                   calls=total,nodes=sum(z["count"] for z in groups),clamped=int(
                       not old and width!=source_width(q,ph,"new")))


def receipts(z,q,ph):
    d=count(q,ph)*q["layers"]
    assert z["calls"]==d and z["assignments"]==d*tokens(q,ph)*q["top"]
    assert set(z["checks"])==set(ARMS)
    other,={u["compare_to"] for u in z["checks"].values()}
    assert other in ARMS and z["checks"][other]["different"]==0
    valid=True
    for k,p in z["checks"].items():
        ok=all(p[key] for key in ("permutation","bounds","lengths","segments"))
        assert 0<=p["different"]<=z["assignments"]
        valid=ok and valid
        yield dict(arm=k,when=z["when"],calls=d,assignments=z["assignments"],
                   valid=int(ok),compare_to=other,different=p["different"])
    assert z["passed"]==valid


def timing(items,q,ph):
    n=BLOCKS if ph=="prefill" else count(q,ph)
    assert len(items)==(1 if ph=="prefill" else SWEEPS)
    for i,t in enumerate(items):
        assert t["kind"]=="time" and t["phase"]==ph and t["prep"]=="evict" and t["inner"]==1
        assert t["wall_s"]>0 and set(t["samples"])==set(ARMS)
        assert len(t["order"])==n and all(sorted(z)==sorted(ARMS) for z in t["order"])
        if ph=="decode":
            assert t["sweep"]==i
        sums={}
        for k,values in t["samples"].items():
            assert len(values)==n and all(isfinite(x) and x>0 for x in values)
            sums[k]=median(values) if ph=="prefill" else sum(values)
        for k in ARMS:
            ys=t["samples"][k]
            xs=t["samples"]["old"]
            yield dict(arm=k,sweep=i,n=n,us=sums[k],old_us=sums["old"],ratio=sums[k]/sums["old"],
                       delta=sums[k]-sums["old"],above=sum(y>1.2*x for x,y in zip(xs,ys,strict=True)),
                       old_first=sum(z.index("old")<z.index(k) for z in t["order"]))


def parse(folder,k,r,mem,tests,trace,smoke=False):
    raw=data(folder/f"{k}-{r}.jsonl.gz")
    assert raw[0]["seed"]==seed(k,r)
    cfg=raw[1]
    builds={v["side"]:v for v in read(LEDGER) if int(v["pr"])==PR}
    assert cfg["kind"]=="configuration" and cfg["variants"]==check() and cfg["builds"]==builds
    assert (cfg["pr"],cfg["model"],cfg["run"],cfg["smoke"])==(PR,k,r,smoke)
    cases=design(k,r)
    parts=by(raw[2:-2],("position","part"))
    assert list(parts)==[(i,j) for i in range(6) for j in range(2)]
    peak=0
    invalid=[]
    for i,j in enumerate(order(k,r)):
        q=cases[j]
        assert {parts[i,v][0]["phase"] for v in (0,1)}==set(PHASES)
        for pos in range(2):
            body=parts[i,pos]
            a,b=body[0],body[-1]
            assert a["kind"]=="case" and a["q"]==q
            ph=a["phase"]
            tag=dict(model=k,run=r,position=i,request=j,part=pos)
            assert all(all(t[w]==v for w,v in tag.items()) for t in body)
            e,l,h=q["experts"],q["layers"],q["top"]
            n=tokens(q,ph)
            assert a["layout"]==[count(q,ph),l,n,h]
            assert a["stride"]==[n*h,h,1]
            z=dict(**tag,phase=ph,domain=q["domain"],split=q["split"],experts=e,top=h,layers=l,
                   tokens=n,steps=count(q,ph))
            assert [t["kind"] for t in body[:15]]==["case"]+["memory"]*12+["setup","check"]
            alloc=body[1:13]
            assert {(t["layer"],t["arm"]) for t in alloc}=={(w,x) for w in (0,l-1) for x in ARMS}
            mem.extend(dict(**z,**allocation(t,q,ph)) for t in alloc)
            trace.extend(dict(**z,**t) for t in launches(q,ph,body[13]["nodes"]))
            pre,post=body[14],body[-2]
            assert post["kind"]=="check" and (pre["when"],post["when"])==("before","after")
            for w in (pre,post):
                tests.extend(dict(**z,**t) for t in receipts(w,q,ph))
            ok=pre["passed"] and post["passed"] and b["intact"]
            assert b["kind"]=="finish" and b["valid"]==ok and b["elapsed"]>0 and b["peak"]>=peak
            peak=b["peak"]
            if not ok:
                invalid.append([j,ph])
            if smoke or not pre["passed"]:
                assert len(body)==17
            else:
                for v in timing(body[15:-2],q,ph):
                    yield dict(**z,valid=int(ok),**v)
    assert raw[-2]["kind"]=="complete" and raw[-2]["n"]==12
    assert raw[-2]["failures"]==invalid and raw[-2]["peak"]==peak


def preflight(folder,models=FAMILIES):
    for k in models:
        mem,tests,trace=[],[],[]
        assert not list(parse(folder,k,0,mem,tests,trace,True))
        assert len(mem)==len(tests)==144 and len(trace)==72
        print(k,len(mem),"allocation records",sum(t["calls"] for t in tests),"validated helper calls",
              sum(not t["valid"] for t in tests),"invalid",flush=True)
