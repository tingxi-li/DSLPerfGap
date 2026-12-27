"""Reusing correctness tests for performance regression screening on the A100."""
from argparse import ArgumentParser
from pathlib import Path
import re
from statistics import median

import numpy as np

from .build import HERE,RESULTS
from .design import read
from .ggml_design import REPO
from .ggml_report import gate
from .graph_report import ROOT,by
from .policies import COUNTS,first_alarms,uniform_count
from .stats import write_csv
from .suite_check import parse,preflight
from .suite_interaction import table,summaries
from .suite_design import MENUS,PHASES,PLANS,RMS,TOP,check,ordering


def observed(dest):
    keys="n m y z k ties inf".split()
    original=[q for q in read(HERE/"suite_inputs.csv") if int(q["pr"])==TOP]
    runs=read(dest/"topk_tests.csv")
    assert len(runs)==2*len(original)
    for side in ("old","new"):
        local=[q for q in runs if q["side"]==side]
        for row,a in zip(original,local,strict=True):
            assert row["record"]==a["record"]
            assert all(row[key]==a[key] for key in keys+["dtype"])
            assert a["valid"]==a["supported"]==a["passed"]==row["passed"]=="1"
    return len(original)


def combine(items,allruns):
    groups=by(allruns,("pr","index","phase"))
    for q in items:
        for ph in PHASES:
            a,b,c=sorted(groups[q["pr"],q["index"],ph],key=lambda v:v["run"])
            assert [a["run"],b["run"],c["run"]]==[0,1,2]
            valid=all(t["valid"] for t in (a,b,c))
            w=dict(**q,phase=ph,valid=int(valid),seconds0=a["seconds"])
            if valid:
                lo,hi=min(b["lo"],c["lo"]),max(b["hi"],c["hi"])
                floor=min(b["delta_lo"],c["delta_lo"])
                strict=min(b["strict"],c["strict"])
                w.update(harmed=int(lo>1.20),gain=int(hi<1/1.10),lower=lo,upper=hi,lower_us=floor,
                         adjusted=int(strict>1.20),alarm=int(a["ratio"]>1.20),
                         alarm2=int(a["ratio"]>1.20 and a["delta"]>2),
                         harm2=int(lo>1.20 and floor>2),aa=int(min(b["aa_lo"],c["aa_lo"])>1.2),
                         stable=int(b["aa_stable"] and c["aa_stable"]),
                         ratio0=a["ratio"],ratio1=b["ratio"],ratio2=c["ratio"])
                for key in ("old_us","new_us","ratio","delta"):
                    w[key]=median(t[key] for t in (a,b,c))
            yield w


def panels(pool):
    for name in MENUS+("dev","public"):
        selected=[q for q in pool if q[name]]
        if selected:
            yield name,selected
    for name,positive,negative in (("ci_only","ci","perf"),("perf_only","perf","ci")):
        yield name,[q for q in pool if q[positive] and not q[negative]]
    overlap=[q for q in pool if q["ci"] and q["perf"]]
    if overlap:
        yield "both",overlap
    if pool[0]["pr"]==TOP:
        for key in ("ties","inf"):
            yield key,[q for q in pool if q["ci"] and q[key]]
        yield "regular",[q for q in pool if q["ci"] and not q["ties"] and not q["inf"]]
    else:
        yield "view",[q for q in pool if q["view"]]
        yield "inplace",[q for q in pool if q["inplace"]]
        yield "regular",[q for q in pool if q["ci"] and not q["view"] and not q["inplace"]]


def report(name,part):
    assert part
    valid=[q for q in part if q["valid"]]
    row=dict(pr=part[0]["pr"],phase=part[0]["phase"],menu=name,n=len(part),valid=len(valid),
             passages=len({q["stratum"] for q in part}),seconds0=sum(q["seconds0"] for q in part))
    if valid:
        top=max(valid,key=lambda q:q["ratio"])
        row.update(worst=top["ratio"],index=top["index"],delta=top["delta"],
                   harmful=" ".join(str(q["index"]) for q in valid if q["harmed"]),
                   max_us=max(q["delta"] for q in valid))
        for k in ("harmed","gain","alarm","alarm2","harm2","aa","stable","adjusted"):
            row[k]=sum(q[k] for q in valid)
    if len(valid)==len(part):
        for r in range(3):
            g=gate([q[f"ratio{r}"] for q in part])
            row.update({k+str(r):v for k,v in g.items()})
        row.update(repeated=int(all(row[f"passed{r}"] for r in range(3))))
    return row


def orders(dev,items):
    paths=ordering(dev,items)
    p=dev["pr"]
    if p==RMS:
        corrected=[dict(x,stratum="scalar" if x["view"] and x["n"]%4 else x["stratum"]) for x in items]
        paths["stride"]=ordering(dev,corrected)["path"]
    points=[v[:4]+(v[5],) for v in REPO[p]]
    def origin(q):
        if q["ci"]:
            return (0,min(map(int,q["ids"].split())))
        if q["perf"]:
            return (1,points.index(tuple(q[k] for k in ("n","m","y","z","k"))))
        return (2,q["index"])
    paths["source"]=[v["index"] for v in sorted(items,key=origin)]
    return paths


def policies(name,part,dev):
    # We cannot score incomplete pools. Missing measurements never count
    # as labels or warnings. The panel table still reports their presence.
    if not all(v["valid"] for v in part):
        return
    pool=[v for v in part if not v["dev"]]
    assert pool
    where={v["index"]:i for i,v in enumerate(pool)}
    plan=orders(dev,pool)
    for k in COUNTS:
        n=min(k,len(pool))
        for scale in ("relative","plus2"):
            absolute=scale=="plus2"
            alarm=[v["alarm2" if absolute else "alarm"] for v in pool]
            label=[v["harm2" if absolute else "harmed"] for v in pool]
            cost=[v["seconds0"] for v in pool]
            tag=dict(pr=dev["pr"],phase=dev["phase"],menu=name,budget=k,cap=n,n=len(pool),
                     scale=scale,harm=sum(label),alarms=sum(alarm),
                     possible=sum(a and b for a,b in zip(alarm,label,strict=True)))
            yield dict(**tag,policy="uniform",**uniform_count(alarm,label,cost,n))
            for policy,seq in plan.items():
                assert len(seq)==len(where) and set(seq)==set(where)
                a=seq[:n]
                v=first_alarms(np.array([[where[j] for j in a]]),alarm,label,cost,"queries",n)
                first=next((i for i in a if alarm[where[i]]),None)
                assert bool(v["located"])==(first is not None and bool(label[where[first]]))
                yield dict(**tag,policy=policy,**v,planned=" ".join(map(str,a)),first=first)


def ties(parts):
    loose={(q["n"],q["m"],q["y"],q["z"],q["k"]):q for q in parts if q["ci"] and not q["ties"] and not q["inf"]}
    for x in parts:
        if not x["ci"] or not x["ties"]:
            continue
        dim=x["n"],x["m"],x["y"],x["z"],x["k"]
        if dim not in loose:
            continue
        t=loose[dim]
        ok=int(t["valid"] and x["valid"])
        v=dict(pr=x["pr"],phase=x["phase"],regular=t["index"],requested=x["index"],width=x["width"],
               rows=x["rows"],k=x["k"],path=x["stratum"],duplicate=int(x["k"]>=4),valid=ok)
        if ok:
            v.update(regular_ratio=t["ratio"],requested_ratio=x["ratio"],
                     interaction=x["ratio"]/t["ratio"],regular_harm=t["harmed"],requested_harm=x["harmed"])
        yield v


def signatures(nodes,items):
    table={(x["pr"],x["index"]):x for x in items}
    pairs=by(nodes,("pr","index","run","arm"))
    for (p,i,r),batch in by(nodes,("pr","index","run")).items():
        x=table[p,i]
        observed=dict(pr=p,index=i,run=r,ci=x["ci"],perf=x["perf"],view=x["view"],
                      proxy=x["stratum"],width=x["width"])
        for a in ("old","new"):
            kernels=[v for v in pairs[p,i,r,a] if v["kind"]==0]
            assert kernels
            observed[a+"_count"]=len(kernels)
            if p==TOP:
                def any_name(label):
                    return any(label in v.get("kernel","") for v in kernels)
                label=("radix" if any_name("top_k_radix") else "bitonic" if any_name("k_argsort_f32") else
                       "cub" if any_name("init_indices") else "unresolved")
                observed[a]=label
            else:
                assert len(kernels)==1
                h=kernels[0]
                match=re.search(r"__nv_bfloat16Li(\d+)ELi(\d+)ELb(\d)E",h["kernel"])
                assert match is not None
                block,unroll,vector=map(int,match.groups())
                assert h["block"]==[block,1,1]
                observed.update({a+"_block":block,a+"_unroll":unroll,a+"_vec":vector})
                observed[a]="vector" if vector else "scalar"
        if p==TOP:
            observed.update(proxy_mismatch=int(observed["new"]!=x["stratum"]))
        else:
            interested=bool(x["width"]%4==0 and x["n"]%4==0 and 2048<x["width"]<=4096)
            observed.update(proxy_mismatch=int(observed["new_vec"]!=int(x["stratum"]!="scalar")),
                            active=int(interested),changed=int((observed["old_block"],observed["old_unroll"])!=
                                                             (observed["new_block"],observed["new_unroll"])))
        yield observed


def assertions(items,records,checks):
    t=by(records,("pr","index"))
    measured=by(checks,("pr","index"))
    for v in items:
        k=v["pr"],v["index"]
        a=sorted(t[k],key=lambda q:q["run"])
        assert len(a)==3
        points=measured[k]
        z=[q for q in points if q["arm"]=="new"]
        row=dict(pr=k[0],index=k[1],ci=v["ci"],ties=v["ties"],inf=v["inf"],inplace=v["inplace"],
                 view=v["view"],valid=int(all(q["valid"] for q in a)),checks=len(points),
                 digest_n=len({q["digest"] for q in a}),invalid=sum(not q["valid"] for q in points),
                 direct_difference=sum(not q["reproduce"] for q in z),
                 duplicate_difference=sum(not q["identical"] and q["arm"]=="aa" for q in points),
                 old_difference=sum(not q["identical"] for q in z))
        if k[0]==TOP:
            row.update(set_difference=sum(not q["same_indices"] for q in z))
        else:
            row.update(rounded_equal=sum(q["exact"] for q in z),peak=max(q["scaled"] or 0 for q in z))
        yield row


def process(items,records,checks,nodes,runs):
    summary=list(combine(items,runs))
    entries=list(assertions(items,records,checks))
    graphs=list(signatures(nodes,items))
    if all(v["valid"] for v in entries):
        assert len(entries)==795 and len(graphs)==795*3 and len(checks)==795*3*3*4
        assert all(x["checks"]==36 and not x["invalid"] for x in entries)
    tables=dict(records=records,checks=checks,nodes=nodes,runs=runs,cells=summary,
                correctness=entries,dispatch=graphs,panels=[],paths=[],policies=[],ties=[])
    for (p,ph),pool in by(summary,("pr","phase")).items():
        dev,=[q for q in pool if q["dev"]]
        for name,part in panels(pool):
            tables["panels"].append(report(name,part))
            if name in MENUS:
                tables["policies"]+=list(policies(name,part,dev))
                for path,subset in by(part,("stratum",)).items():
                    tables["paths"].append(dict(stratum=path[0],**report(name,subset)))
        if p==TOP:
            tables["ties"]+=list(ties(pool))
    return tables


def main(root=RESULTS,dest=ROOT):
    assert observed(dest)==533
    d=check()
    records,checks,nodes,runs=[],[],[],[]
    for p in PLANS:
        for r in range(3):
            runs+=list(parse(root/"suite",p,r,records,checks,nodes))
    tables=process(d,records,checks,nodes,runs)
    tables["interaction"]=list(table(root/"suite",tables["ties"],records))
    tables["effects"]=list(summaries(tables["interaction"]))
    for name,rows in tables.items():
        assert rows,name
        write_csv(dest/f"suite_{name}.csv",rows)
    for v in tables["panels"]:
        if v["menu"] in MENUS:
            print(v["pr"],v["phase"],v["menu"],v["valid"],v.get("harmed"),
                  v.get("adjusted"),v.get("harm2"),v.get("gain"),v.get("repeated"))


if __name__=="__main__":
    parser=ArgumentParser()
    parser.add_argument("--smoke",type=Path)
    parser.add_argument("--only",type=int,choices=tuple(PLANS))
    args=parser.parse_args()
    if args.smoke:
        preflight(args.smoke,args.only)
    else:
        main()
