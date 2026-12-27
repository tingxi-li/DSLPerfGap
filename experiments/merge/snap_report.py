"""O. Ratios, timing budgets and falsification checks for same-output manipulations."""
from argparse import ArgumentParser
from pathlib import Path
from statistics import median

from .build import RESULTS
from .graph_report import ROOT,by
from .snap_check import COUNT,builds,parse,preflight
from .snap_design import GROUPS,design
from .snap_sources import NAMES
from .stats import write_csv


def confirm(xs):
    a,b,c=sorted(xs,key=lambda z:z["run"])
    assert [z["run"] for z in (a,b,c)]==[0,1,2]
    lo=min(b["lower"],c["lower"])
    hi=max(b["upper"],c["upper"])
    low=min(b["low_us"],c["low_us"])
    high=max(b["high_us"],c["high_us"])
    strict=min(b["strict"],c["strict"])
    top=max(b["strict_hi"],c["strict_hi"])
    out=dict(lower=lo,upper=hi,low_us=low,high_us=high,strict_lo=strict,strict_hi=top,
             screen=int(a["ratio"]>1.20),screen_gain=int(a["ratio"]<1/1.1),
             harm=int(lo>1.20),gain=int(hi<1/1.1),harm2=int(lo>1.20 and low>2),
             gain2=int(hi<1/1.1 and high< -2),adj_harm=int(strict>1.20),adj_gain=int(top<1/1.1),
             up=int(lo>1),down=int(hi<1))
    for k in ("ratio","delta","old_us","new_us"):
        out[k]=median(x[k] for x in xs)
        for x in xs:
            out[k+str(x["run"])]=x[k]
    return out


def cells(observed):
    groups=by(observed,("index","phase","base","target"))
    catalog=design()
    for (i,phase,base,target),xs in sorted(groups.items()):
        z=confirm(xs)
        noise=groups[i,phase,"old","aa"]
        stable=all(1/1.05<=x["ratio"]<=1.05 or abs(x["delta"])<2 for x in noise if x["run"])
        z.update(stable=int(stable),aa=max(abs(x["ratio"]-1) for x in noise if x["run"]),
                 aa_us=max(abs(x["delta"]) for x in noise if x["run"]),
                 confirmed=int(z["screen"] and z["harm"]),
                 robust=int(stable and z["harm2"] and z["adj_harm"]),
                 robust_gain=int(stable and z["gain2"] and z["adj_gain"]))
        yield dict(**catalog[i],phase=phase,base=base,target=target,**z)


def profile(table):
    for name in (*NAMES,"anchor"):
        alternatives=[q for q in design() if q["name"]==name and q["use_ptr"]]
        for q in alternatives:
            i=q["index"]
            def get(k="new",base="old",p="fill"):
                return table[i,p,base,k]
            f=get()
            path=get(p="ptr")
            row={k:v for k,v in q.items() if k not in ("bag","counts")}
            row.update(avg=q["m"]/q["n"],matched_grid=int(q["old_grid"]==q["new_grid"]))
            for title,t in (("fill",f),("ptr",path),("stock",get("stock","new","ptr")),
                            ("small",get("new_fewer")),("large",get("new","old_more")),
                            ("g1",get("group1")),("old_more",get("old_more")),
                            ("new_fewer",get("new_fewer","new"))):
                for metric in ("ratio","delta","harm","gain","robust","robust_gain"):
                    row[title+"_"+metric]=t[metric]
            if name!="anchor":
                for qq in design():
                    if qq["name"]==name and qq["mode"]!="raw":
                        t=table[qq["index"],"fill","old","new"]
                        for key in ("ratio","harm","gain","robust","robust_gain"):
                            row[qq["mode"]+"_"+key]=t[key]
            choices=("old",*GROUPS,"new")
            def score(k,r):
                return 1. if k=="old" else get(k)["ratio"+str(r)]
            # One input at a time. Avoid optimizing the reported confirmation data.
            picked=min(choices,key=lambda k:score(k,0))
            row.update(pick=picked,pick1=score(picked,1),pick2=score(picked,2))
            yield row


def curves(table):
    for n in (4096,32768,1048576):
        for mode in ("clustered","periodic","permuted","hub"):
            if mode=="hub" and n!=1048576:
                continue
            seq=[x for (i,p,b,t),x in table.items() if (p,b,t)==("fill","old","new") and
                 x["n"]==n and x["family"]=="controlled" and x["mode"] in (mode,"even")]
            seq.sort(key=lambda x:x["h"])
            assert [x["h"] for x in seq]==[1<<k for k in range(2,19 if mode=="hub" else 13)]
            assert len({(x["old_grid"],x["new_grid"],x["n"],x["m"]) for x in seq})==1
            for comparison in ("native","small","large"):
                pair={"native":("old","new"),"small":("old","new_fewer"),"large":("old_more","new")}[comparison]
                cases=[table[q["index"],"fill",*pair] for q in seq]
                first=next((x["h"] for x in cases if x["gain"]),None)
                yield dict(n=n,m=4*n,placement=mode,comparison=comparison,
                           count=len(cases),start=cases[0]["ratio"],end=cases[-1]["ratio"],
                           first_gain=first,last_harm=max((x["h"] for x in cases if x["harm"]),default=None),
                           exceptions=sum(x["h"]>first and not x["gain"] for x in cases) if first else None,
                           ratio="|".join(format(x["ratio"],".5f") for x in cases),
                           signs="".join("H" if x["harm"] else "G" if x["gain"] else "." for x in cases))


def main(root=RESULTS,dest=ROOT):
    meta=builds(root)
    measured,records,nodes=[],[],[]
    for r in range(3):
        measured.extend(parse(root/"snap"/f"rows-{r}.jsonl.gz",r,meta,records,nodes))
    assert len(records)==3*COUNT and len(nodes)==3*1558
    results=list(cells(measured))
    lookup={(z["index"],z["phase"],z["base"],z["target"]):z for z in results}
    assert len(lookup)==len(results)==12*151+3*12
    natural=list(profile(lookup))
    assert len(natural)==12
    paths=list(curves(lookup))
    for name,items in dict(nodes=nodes,records=records,runs=measured,cells=results,
                           profiles=natural,curves=paths).items():
        write_csv(dest/f"snap_{name}.csv",items)
    raw=[x for x in natural if x["mode"]=="raw"]
    print("SNAP 10 graphs, confirmed harm/gain")
    for k in ("fill","ptr","small","large","even","permuted","sorted"):
        print(k,*(sum(x[k+"_"+field] for x in raw) for field in ("harm","gain")))


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("--smoke",type=Path)
    args=p.parse_args()
    if args.smoke:
        preflight(args.smoke)
    else:
        main()
