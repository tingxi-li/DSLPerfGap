"""K4. Compare decisions on the identical request and each controlled ablation."""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path

from .build import RESULTS
from .graph_report import ROOT,by
from .joint_check import ARMS,PAIRS,PHASES,parse,verify
from .stats import write_csv


def preflight(folder,root=RESULTS):
    records,checks,nodes=[],[],[]
    assert not list(parse(folder/"joint-0.jsonl.gz",0,root,records,checks,nodes,True))
    assert len(records)==127 and len(checks)==len(nodes)*3==len(records)*len(ARMS)*3
    print("K4 untimed",len(records),"inputs",len(nodes),"graphs",len(checks),"checks",
          Counter(t["arm"] for t in checks if not t["valid"]))


def classify(values):
    x,y,z=sorted(values,key=lambda t:t["run"])
    assert [q["run"] for q in (x,y,z)]==[0,1,2] and all(q["repo"]==x["repo"] for q in (y,z))
    ok=all(t["valid"] for t in values)
    lower=min(y["lo"],z["lo"])
    upper=max(y["hi"],z["hi"])
    harm=lower>1.20
    gain=upper<1/1.10
    stable=min(y["stable"],z["stable"])
    strict=min(y["strict_lo"],z["strict_lo"])
    speed=min(y["speedup_lo"],z["speedup_lo"])
    floor=min(y["delta_lo"],z["delta_lo"])
    ceiling=max(y["delta_hi"],z["delta_hi"])
    out=dict(repo=x["repo"],valid=int(ok),stable=stable,lower=lower,upper=upper,
             strict_lo=strict,speedup_lo=speed,delta_lower=floor,delta_upper=ceiling,
             harmed=int(ok and harm),gain=int(ok and gain),safe=int(ok and upper<=1.20),
             robust=int(ok and stable and harm and strict>1.20 and floor>2),
             benefit=int(ok and stable and gain and speed>1.1 and ceiling< -2),
             aa=max(abs(t["aa"]-1) for t in (y,z)),sham=max(abs(t["sham"]-1) for t in (y,z)))
    for k in ("old_us","new_us","ratio","delta"):
        out[k]=(y[k]+z[k])/2
        for v in (x,y,z):
            out[k+str(v["run"])]=v[k]
    return out


def combine(runs):
    g=by(runs,("index","phase","before","after"))
    for q in verify():
        for phase in PHASES:
            for a,b in PAIRS:
                key=q["index"],phase,a,b
                yield dict(**q,phase=phase,before=a,after=b,**classify(g.pop(key)))
    assert not g


def comparison(cells):
    for (i,ph),items in sorted(by(cells,("index","phase")).items()):
        t={(v["before"],v["after"]):v for v in items}
        assert len(t)==len(items)==len(PAIRS)
        a,b=t["old","new"],t["l_old","l_new"]
        z={k:a[k] for k in ("index","phase","stage","series","parent","m","groups","per_group","dtype",
                            "boundary","shift","width","spatial","bx","tile","old","new")}
        z.update(valid=int(a["valid"] and b["valid"]),same_alarm=int(a["harmed"]==b["harmed"]),
                 opposite=int((a["harmed"] and b["gain"]) or (b["harmed"] and a["gain"])),
                 both=int(a["harmed"] and b["harmed"]))
        for name,x in (("pt",a),("lg",b),("restore",t["old","b512"]),
                       ("force",t["old","b32"]),("swap",t["b32","b512"]),
                       ("ablate",t["new","b512"]),("tile_change",t["l_base","l_double"])):
            z.update({name+"_"+k:x[k] for k in ("ratio","delta","lower","upper","valid","harmed","gain",
                                                    "safe","robust","benefit","old_us","new_us")})
        yield z


def edges(rows):
    for (s,phase),g in sorted(by(rows,("series","phase")).items()):
        if g[0]["stage"]=="replicate":
            assert len(g)==1
            continue
        below,center,above=sorted(g,key=lambda x:x["shift"])
        assert [x["shift"] for x in (below,center,above)]==[-1,0,1]
        for side,a,b in (("left",below,center),("right",center,above)):
            z={k:a[k] for k in ("series","phase","stage","m","per_group","dtype","boundary")}
            z.update(side=side,first=a["index"],second=b["index"],change_block=int(a["bx"]!=b["bx"]),
                     change_tile=int(a["tile"]!=b["tile"]),parent_switch=int(a["old"]!=b["old"]))
            for name in ("pt","lg","restore","force"):
                get=lambda r,k:r[name+"_"+k]
                ok=get(a,"valid") and get(b,"valid")
                z.update({name+"_"+k:v for k,v in dict(valid=int(ok),ratio1=get(a,"ratio"),ratio2=get(b,"ratio"),
                    penalty_change=get(b,"delta")-get(a,"delta"),
                    different=int(ok and get(a,"harmed")!=get(b,"harmed")),
                    crossing=int(ok and (get(a,"harmed") and get(b,"safe") or
                                         get(a,"safe") and get(b,"harmed"))),
                    flip=int(ok and (get(a,"harmed") and get(b,"gain") or
                                     get(a,"gain") and get(b,"harmed")))).items()})
            yield z


def overview(rows):
    for keys,g in sorted(by(rows,("stage","phase")).items()):
        for width in (0,*sorted({v["boundary"] for v in g})):
            t=[r for r in g if not width or width==r["boundary"]]
            both=[r for r in t if r["valid"]]
            z=dict(stage=keys[0],phase=keys[1],boundary=width,n=len(t),valid=len(both),
                   both=sum(r["both"] for r in both),disagree=sum(1-r["same_alarm"] for r in both),
                   opposite=sum(r["opposite"] for r in both))
            for name in ("pt","lg","restore","force","swap"):
                for k in ("valid","harmed","gain","robust","benefit"):
                    z[name+"_"+k]=sum(r[name+"_"+k] for r in both)
            yield z


def main(root=RESULTS,dest=ROOT):
    records,checks,nodes,runs=[],[],[],[]
    for r in range(3):
        runs.extend(parse(root/"joint"/f"joint-{r}.jsonl.gz",r,root,records,checks,nodes))
    assert len(records)==127*3 and len(checks)==len(nodes)*3==len(records)*len(ARMS)*3
    assert len(runs)==len(records)*len(PHASES)*len(PAIRS)
    for g in by(records,("index",)).values():
        assert len(g)==len({t["source"] for t in g})==3
    cells=list(combine(runs))
    shared=list(comparison(cells))
    boundaries=list(edges(shared))
    summary=list(overview(shared))
    assert len(boundaries)==160 and len(shared)==254
    for name,v in dict(records=records,checks=checks,nodes=nodes,runs=runs,cells=cells,
                       shared=shared,edges=boundaries,overview=summary).items():
        write_csv(dest/f"joint_{name}.csv",v)
    print("K4",len(cells),"contrasts",len(shared),"matched workloads × modes")
    for r in summary:
        if not r["boundary"] and r["phase"]=="evict":
            print(r["stage"],r["valid"],r["pt_harmed"],r["lg_harmed"],r["both"],r["opposite"])


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("--smoke",type=Path)
    args=p.parse_args()
    if args.smoke:
        preflight(args.smoke)
    else:
        main()
