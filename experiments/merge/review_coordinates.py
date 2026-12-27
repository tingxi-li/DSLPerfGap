"""Second cross-workload analysis under the fixed 17-input anchor protocol."""
from functools import lru_cache
from itertools import combinations
import json
from statistics import median

from .build import HERE,RESULTS
from .frontier import PRIMARY,TARGETS
from .graph_report import ROOT,by
from .landing import selected
from .match import (CLASSES,K,METRICS,N,adjacent,aggregates,compare,diff,encoded)
from .stats import data,lower_rank,write_csv
from .design import read

CATEGORIES={
    "geometry":set("n m y z spatial shape width out extra scale lengths extent h kv dim dv q prefix depth total bins rows kernel".split()),
    "precision":set("dtype bytes bits".split()),
    "layout":set("layout offset xoff woff boff stride inplace".split()),
    "distribution":set("dist values".split()),
    "setting":set("k opt page causal residual groups axis perm mode off settings".split())}
assert set(CATEGORIES)==set(CLASSES)
TYPE={key:tag for tag,keys in CATEGORIES.items() for key in keys}
assert len(TYPE)==sum(map(len,CATEGORIES.values()))
assert lower_rank(31,4*(N+884))==K==4


def params(sym,op,v):
    ints=lambda names:{k:int(v[k]) for k in names.split()}
    if sym=="I":
        out=dict(**ints("n m y z stride k"),dist=v["dist"])
        if op=="getrows":
            out["rows"]=out.pop("k")
        if op=="norm":
            out["opt"]=out.pop("k")
    elif sym=="J":
        shape,extra,opt,outshape=[json.loads(v[x]) for x in ("shape","extra","opt","out")]
        out=dict(shape=shape,dtype=v["dtype"],dist=v["dist"],offset=int(v["offset"]))
        if op=="expand":
            out.update(out=outshape)
        elif op=="transpose":
            assert opt==[{"f32":4,"f16":2}[v["dtype"]]]
            out.update(perm=extra[0])
        elif op in ("scatter_elements","gather_elements"):
            out.update(extra=extra,axis=opt[0],bytes=opt[1])
        elif op=="onehot":
            out.update(axis=opt[0],depth=opt[1],off=opt[2])
        elif op=="where":
            out.update(extra=extra)
        elif op=="slice":
            out.update(axis=opt[0],extent=opt[1:3],settings=opt[3:])
        elif op in ("tile","resize","upsample"):
            out.update(scale=extra)
        elif op=="pad":
            out.update(settings=extra)
        elif op=="split":
            out.update(axis=opt[0],extra=extra)
        else:
            raise KeyError(op)
    elif sym=="K":
        out=dict(**ints("m n spatial groups xoff woff boff"),dtype=v["dtype"],values=v["values"])
    elif sym=="L":
        a=[int(s) for s in v["params"].split()]
        out=dict(shape=[int(s) for s in v["shape"].split("x")],layout=v["layout"],
                 dtype=v["dtype"],values=v["values"])
        if op=="repeat":
            out.update(total=a[0])
        elif op=="histc":
            out.update(bins=a[0])
        elif op=="depthwise":
            out.update(kernel=a[:2],settings=a[2:])
        elif op=="triangle":
            out.update(settings=a[:2],inplace=a[2])
        elif op in ("select","gather"):
            out.update(rows=a[0],mode=a[1])
        else:
            assert op=="cumsum" and not a
    elif sym=="M":
        out=json.loads(v["params"])
        if op=="expert":
            out["k"]=out.pop("h")
    else:
        raise KeyError(sym)
    assert set(out)<=set(TYPE)
    return out


def normalized(a,b):
    assert a.keys()==b.keys()
    names=[k for k in sorted(a) if encoded(a[k])!=encoded(b[k])]
    assert names
    out=dict(changes=len(names),fields=" ".join(names),single=0,coordinate="",dimension="",adjacent=0,x="",y="")
    if len(names)==1:
        key,=names
        items=list(diff(a[key],b[key],key))
        if len(items)==1 and not items[0][-1]:
            loc,x,y,_=items[0]
            tag=TYPE[key]
            out.update(single=1,coordinate=loc,dimension=tag,adjacent=int(tag=="geometry" and adjacent(x,y)),
                       x=encoded(x),y=encoded(y))
    return out


def plans(include="IJKLM"):
    change={(z["frame"],z["pr"]):z for z in selected()}
    for sym in include:
        name=TARGETS[sym]
        path=HERE/(name+("_inputs.csv" if sym=="I" else "_grid.csv"))
        entries=by([x for x in read(path) if x["core"]=="1"],("pr",))
        for (pr,),g in entries.items():
            s=change[sym,pr]
            assert sorted(int(v["index"]) for v in g)==list(range(17))
            seen=set()
            for v in g:
                a=encoded(params(sym,s["op"],v))
                assert a not in seen,(sym,pr,v["index"],a)
                seen.add(a)
                yield dict(frame=sym,url=s["url"],pr=pr,op=s["op"],phase=PRIMARY[sym],index=int(v["index"]),
                           dev=int(v["dev"]),stratum=v["stratum"],parameters=a)


def bounds(sample,record):
    val=sorted(y/x for x,y in zip(sample["old"],sample["new"],strict=True))
    assert len(val)==31 and val[0]>0 and median(val)==float(record["ratio"])
    assert val[K-1]<=float(record["lo"])<=float(record["hi"])<=val[-K]
    return {"low":val[K-1],"high":val[-K],**{k:float(record[k]) for k in ("lo","hi","ratio","delta")}}


@lru_cache(maxsize=3)
def measured(root,name,stem,phase,r):
    z=data(root/name/f"{stem}-{r}.jsonl.gz")
    return {(str(t["pr"]),int(t["index"])):t["samples"] for t in z if t["kind"]=="time" and t["phase"]==phase}


def collected(inventory,root,dest,include):
    inputs=by(list(plans(include)),("frame","pr"))
    for sym in include:
        name=TARGETS[sym]
        ph=PRIMARY[sym]
        trials={(t["pr"],int(t["index"]),int(t["run"])):t for t in read(dest/(name+"_runs.csv"))
                if t["phase"]==ph and t.get("relation","primary")=="primary" and int(t["run"])>0}
        for t in inventory:
            if t["frame"]!=sym:
                continue
            p=t["pr"]
            g=inputs.pop((sym,p))
            for q in g:
                assert q["url"]==t["url"]
                q.update(admitted=int(t["admitted"]),eligible=int(t["eligible"]),
                         harm=int(t["harm"]) if int(t["admitted"]) else "")
                if not q["eligible"]:
                    continue
                for r in (1,2):
                    stem="ort" if sym=="J" else p
                    s=measured(root,name,stem,ph,r)[p,q["index"]]
                    a=trials[p,q["index"],r]
                    assert int(a["valid"])
                    q.update({k+str(r):v for k,v in bounds(s,a).items()})
                q["gain"]=int(max(q["hi1"],q["hi2"])<1/1.10)
                q["loss"]=int(min(q["lo1"],q["lo2"])>1.20)
                q["strict_gain"]=int(max(q["high1"],q["high2"])<1/1.10)
                q["strict_loss"]=int(min(q["low1"],q["low2"])>1.20)
            if int(t["admitted"]):
                assert sum(x["loss"] for x in g if not x["dev"])==int(t["losses"])
            yield from g
    assert not inputs


def edge(a,b):
    assert a["index"]<b["index"]
    v=compare(a,b)
    v.update(reversal=int(a["loss"] and b["gain"] or b["loss"] and a["gain"]),
             stable_reversal=int(a["strict_loss"] and b["strict_gain"] or b["strict_loss"] and a["strict_gain"]),
             both_gain=int(v["sensitive"] and a["gain"] and b["gain"]),
             both_stable_gain=int(v["sensitive"] and a["strict_gain"] and b["strict_gain"]))
    assert not v["stable_reversal"] or v["reversal"] and v["sensitive"]
    return dict(a=a["index"],b=b["index"],dev=int(bool(a["dev"] or b["dev"])),
                different_path=int(a["stratum"]!=b["stratum"]),
                **normalized(json.loads(a["parameters"]),json.loads(b["parameters"])),**v)


def analyze(cells):
    edges,decisions=[],[]
    for (url,),group in by(cells,("url",)).items():
        if not group[0]["eligible"]:
            continue
        common={k:group[0][k] for k in ("url","frame","pr","op","phase","admitted","harm")}
        pairs=[dict(**common,**edge(a,b)) for a,b in combinations(sorted(group,key=lambda z:z["index"]),2)]
        assert len(pairs)==136
        edges.extend(pairs)
        decisions.extend(aggregates(common,pairs))
    return edges,decisions


def counts(decisions):
    for (scope,kind),group in sorted(by(decisions,("scope","kind")).items()):
        for sample in ("complete","admitted","confirmed","I","J","K","L","M"):
            subset=[v for v in group if sample=="complete" or sample=="admitted" and v["admitted"] or
                    sample=="confirmed" and v["harm"]==1 or sample==v["frame"]]
            if not subset:
                continue
            assert len(subset)==len({v["url"] for v in subset})
            keys=["contrasts","eligible",*METRICS,*("first_"+k for k in METRICS)]
            yield dict(sample=sample,scope=scope,kind=kind,changes=len(subset),
                       **{k:sum(v[k] for v in subset) for k in keys})


def main(root=RESULTS,dest=ROOT):
    cells=list(collected(read(dest/"frontier_inventory.csv"),root,dest,"IJKLM"))
    assert len(cells)==884
    links,prs=analyze(cells)
    for name,table in dict(inputs=cells,pairs=links,changes=prs,counts=list(counts(prs))).items():
        write_csv(dest/f"review_coordinates_{name}.csv",table)
        print(name,len(table))


if __name__=="__main__":
    main()
