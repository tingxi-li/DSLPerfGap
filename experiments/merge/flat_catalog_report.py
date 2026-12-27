"""K2a. Compute guard exposure from saved CPU parameter order."""
from collections import Counter
import json
from math import prod

from .build import RESULTS
from .design import read
from .flat_assets import NETS,SITES,MODELS,resources
from .flat_catalog import CATALOG,INDEX,PREVIEW,VERSION,stamp
from .graph_report import ROOT,by
from .stats import write_csv


def offsets(rows):
    starts={}
    pos=0
    for name,n in rows:
        assert name not in starts and n>=0
        starts[name]=pos
        pos+=n
    return starts,pos


def census(x,registered):
    label=registered["arch"]
    assert label==x["arch"] and x["index"]==int(registered["index"])
    assert (label in PREVIEW)==bool(int(registered["prelim"]))
    z=dict(**registered,ok=int(x["ok"]),supported=0,eligible=0,hit=0,sorted_hit=0,
           distinct=0,exposed=0,fully_exposed=0,any=0,any_exposed=0)
    if not x["ok"]:
        z.update(failure=x["failure"],detail=x["detail"])
        return z,[]
    raw=x["params"]
    places,tot=offsets(raw)
    sorted_places,n=offsets(sorted(raw))
    assert tot==n
    normal=x["dtypes"]==["torch.float32"] and not x["tied"] and x["noncontiguous"]==0
    info=[]
    counts=dict(raw)
    for j,(name,w,b,dims) in enumerate(x["sites"]):
        size=prod(dims)
        assert size==counts[w]==counts[b]
        qualifies=size>0 and size%4==0 and size<=2**24
        misaligned=bool(places[w]%4 or places[b]%4)
        changed=bool(sorted_places[w]%4 or sorted_places[b]%4)
        info.append(dict(arch=label,family=x["family"],site=j,name=name,width=size,
                         gamma=places[w],beta=places[b],gamma_sorted=sorted_places[w],
                         beta_sorted=sorted_places[b],qualified=int(qualifies),supported=int(normal),
                         exposed=int(qualifies and misaligned),sorted_exposed=int(qualifies and changed)))
    candidates=sum(q["qualified"] for q in info)
    exposure=sum(q["exposed"] for q in info)
    other=sum(q["sorted_exposed"] for q in info)
    z.update(family=x["family"],tied=len(x["tied"]),noncontiguous=x["noncontiguous"],dtypes=" ".join(x["dtypes"]),
             parameters=tot,arrays=len(raw),transitions=sum(k%4!=0 for _,k in raw),
             skipped=sum(x["skipped"].values()),supported=int(normal),registered=len(info),
             distinct=candidates,exposed=exposure,other=other,any=int(candidates>0),any_exposed=int(exposure>0),
             eligible=int(normal and candidates>0),hit=int(normal and exposure>0),sorted_hit=int(normal and other>0),
             fully_exposed=int(normal and candidates>0 and exposure==candidates))
    return z,info


def cross_check(architectures,sites):
    summary=read(NETS)
    saved=read(SITES)
    assert {z["model"] for z in summary}==set(MODELS)
    for x in summary:
        model=x["model"]
        record=resources(model)[0]
        assert (x["repo"],x["revision"])==(record["repo"],record["revision"])
        k=x["repo"].split("/")[1].split(".")[0]
        q,=[t for t in architectures if t["arch"]==k]
        assert q["ok"] and q["eligible"] and q["family"]==x["family"]
        # The chosen head can change the tail of the parameter list.
        expected=[v for v in sites if v["arch"]==k]
        actual=[v for v in saved if v["model"]==model]
        assert len(actual)==len(expected)==int(x["sites"])
        assert sum(int(v["exposed"]) for v in actual)==int(x["exposed"])
        for a,b in zip(expected,actual,strict=True):
            assert a["name"]==b["name"] and a["width"]==int(b["width"])
            assert all(a[val]%4==int(b[val])%4 for val in ("gamma","beta"))
        yield dict(model=model,arch=k,arrays_match=int(q["arrays"]==int(x["arrays"])),
                   total_matches=int(q["parameters"]==int(x["parameters"])),sites=len(actual),
                   offsets_match=1,exposed=x["exposed"])


def aggregate(items,scope):
    eligible=[x for x in items if x["eligible"]]
    return dict(scope=scope,n=len(items),constructed=sum(x["ok"] for x in items),
                supported=sum(x["supported"] for x in items),any=sum(x["any"] for x in items),
                any_exposed=sum(x["any_exposed"] for x in items),relevant=len(eligible),
                exposed=sum(x["hit"] for x in items),sorted_hit=sum(x["sorted_hit"] for x in items),
                fully_exposed=sum(x["fully_exposed"] for x in items),
                sites=sum(x["distinct"] for x in eligible),exposed_sites=sum(x["exposed"] for x in eligible),
                sorted_sites=sum(x["other"] for x in eligible),
                families=len({x["family"] for x in eligible}),
                families_hit=len({x["family"] for x in eligible if x["hit"]}))


def main(root=RESULTS,dest=ROOT):
    registry=read(INDEX)
    assert len(registry)==1062 and sum(int(q["tags"]) for q in registry)==1689
    assert sum(int(q["prelim"]) for q in registry)==8
    arch=[]
    sites=[]
    with (root/CATALOG).open() as f:
        meta=json.loads(next(f))
        assert meta["timm"]==VERSION and meta["stamp"]==stamp()
        for r,line in zip(registry,f,strict=True):
            z,q=census(json.loads(line),r)
            arch.append(z)
            sites.extend(q)
    linked=list(cross_check(arch,sites))
    families=[aggregate(g,k[0]) for k,g in sorted(by([x for x in arch if x["ok"]],("family",)).items())]
    summary=[aggregate(arch,"all"),aggregate([x for x in arch if not int(x["prelim"])],"outside_eight"),
             aggregate([x for x in arch if int(x["prelim"])],"preview")]
    for key,group in (("registry",arch),("potential",sites),("families",families),
                      ("matching",linked),("census",summary)):
        write_csv(dest/f"flat_{key}.csv",group)
    print(summary[0])


if __name__=="__main__":
    main()
