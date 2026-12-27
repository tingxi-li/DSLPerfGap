"""K. Estimate forward regressions with held queries and separately paired offsets."""
from argparse import ArgumentParser
from pathlib import Path
from statistics import median

from .aten_check import manifest,parse,preflight
from .aten_design import PHASES,verify
from .aten_evidence import DOCUMENTED,EVIDENCE
from .aten_frame import SELECT,revisions
from .build import RESULTS
from .ggml_report import gate
from .graph_report import ROOT,by
from .policies import strategy_rows,summarize
from .stats import write_csv


def cells(measurements):
    groups=by(measurements,("pr","index","phase"))
    for z in verify():
        for phase in PHASES:
            q=groups[z["pr"],z["index"],phase]
            a,b,c=sorted(q,key=lambda v:v["run"])
            assert [v["run"] for v in (a,b,c)]==[0,1,2]
            ok=all(v["valid"] for v in q)
            x=dict(**z,phase=phase,valid=int(ok),timed=sum("ratio" in v for v in q),seconds0=a["seconds"])
            if ok:
                assert x["timed"]==3
                lo=min(b["lo"],c["lo"])
                hi=max(b["hi"],c["hi"])
                floor=min(b["delta_lo"],c["delta_lo"])
                strict=min(b["strict_lo"],c["strict_lo"])
                stable=min(b["stable"],c["stable"])
                x.update(lower=lo,upper=hi,delta_lower=floor,strict_lo=strict,
                         aa=max(abs(v["aa"]-1) for v in (b,c)),aa_harm=int(min(b["aalo"],c["aalo"])>1.20),
                         harmed=int(lo>1.20),gain=int(hi<1/1.10),alarm=int(a["ratio"]>1.20),
                         adjusted=int(strict>1.20),harm2=int(lo>1.20 and floor>2),stable=stable,
                         robust=int(stable and lo>1.20 and strict>1.20 and floor>2))
                for k in ("ratio","old_us","new_us","delta"):
                    x[k]=median(t[k] for t in q)
                    for t in q:
                        x[k+str(t["run"])]=t[k]
            yield x


def screen(group,which,people,aligned=False):
    first=group[0]
    p=first["pr"]
    assert first["index"]==0 and first["dev"]
    assert all(q["phase"]==first["phase"] and q["pr"]==p for q in group)
    field="panel" if which=="weighted" else which
    chosen=[q for q in group if q[field]]
    test=[q for q in group if q["core"] and not q["dev"] and (not aligned or q["layout"]=="aligned")]
    assert chosen and (len(test)==16 or aligned) and not any(v[field] for v in test)
    ok=all(v["valid"] for v in chosen+test)
    devok=all(v["valid"] for v in chosen)
    base=[v for v in chosen for j in range(v["occurrences"] if which=="weighted" else 1)]
    out=dict(study="aten",project="pytorch",pr=p,id=p,author=people[p],op=first["op"],gate=which,
             phase=first["phase"],evidence=EVIDENCE[p][0],public=int(p in DOCUMENTED),
             queries="aligned" if aligned else "all",examples=len(chosen),weighted=len(base),
             n_held=len(test),complete=int(ok),primary=0,repeated=0,harm=None)
    if devok:
        for r in range(3):
            g=gate([v["ratio"+str(r)] for v in base])
            out.update({k+str(r):x for k,x in g.items()})
        out["primary"]=int(ok and out["passed0"])
        out["repeated"]=int(out["primary"] and out["passed1"] and out["passed2"])
        out.update(panel_harm=sum(v["harmed"] for v in chosen),panel_gain=sum(v["gain"] for v in chosen))
    if ok:
        n=sum(v["harmed"] for v in test)
        robust=sum(v["robust"] for v in test)
        top=max(test,key=lambda v:v["ratio"])
        out.update(harm=int(n>0),harms=n,gains=sum(v["gain"] for v in test),robust=int(robust>0),
                   consistent=int(out["repeated"] and robust>0),robust_inputs=robust,
                   worst=top["ratio"],worst_index=top["index"],alarms=sum(v["alarm"] for v in test),
                   aa_harm=sum(v["aa_harm"] for v in test),adjusted=int(any(v["adjusted"] for v in test)),
                   floor=int(any(v["harm2"] for v in test)))
    return out,test


def rates(gates):
    for key,g in sorted(by(gates,("phase","gate","queries")).items()):
        if key[1] in ("visible","weighted"):
            continue
        assert len(g)==8
        first={o:min(k for k,v in SELECT.items() if v==o) for o in set(SELECT.values())}
        # Use landing date, then ID, for multiple changes in one lineage.
        versions=revisions()
        for v in g:
            old=first[v["op"]]
            if versions[v["pr"]]["date"]<versions[old]["date"]:
                first[v["op"]]=v["pr"]
        for label,part in (("all",g),("public",[x for x in g if x["public"]]),
                           ("body",[x for x in g if x["evidence"]=="body"]),
                           ("proxy",[x for x in g if not x["public"]]),
                           ("first",[x for x in g if x["pr"]==first[x["op"]]])):
            subset=[v for v in part if v["primary"]]
            count=sum(v["n_held"] for v in subset)
            yield dict(phase=key[0],gate=key[1],queries=key[2],subset=label,n=len(part),
                       valid=sum(v["complete"] for v in part),admitted=len(subset),
                       harmed=sum(v["harm"] for v in subset),repeated=sum(v["repeated"] for v in subset),
                       robust=sum(v["robust"] for v in subset),consistent=sum(v["consistent"] for v in subset),
                       harm_inputs=sum(v["harms"] for v in subset),queries_n=count,
                       authors=len({v["author"] for v in subset}),ops=len({v["op"] for v in subset}))


def offsets(rows):
    indexed={(q["pr"],q["phase"],q["source_id"],q["values"],q["layout"]):q for q in rows}
    assert len(indexed)==len(rows)
    for q in rows:
        if q["layout"]=="aligned":
            continue
        v=indexed.get((q["pr"],q["phase"],q["source_id"],q["values"],"aligned"))
        if v is None:
            assert q["stage"]=="query"
            continue
        assert all(q[k]==v[k] for k in ("m","n","dtype","values","spatial","groups"))
        z=dict(pr=q["pr"],phase=q["phase"],source_id=q["source_id"],index=q["index"],
               origin=v["index"],stage=q["stage"],m=q["m"],n=q["n"],dtype=q["dtype"],
               eligible=int(q["n"]%4==0),layout=q["layout"],before=v["stratum"],after=q["stratum"],
               valid=int(v["valid"] and q["valid"]))
        if z["valid"]:
            z.update(origin_ratio=v["ratio"],ratio=q["ratio"],origin_harm=v["harmed"],
                     harmed=q["harmed"],gain=q["gain"],origin_gain=v["gain"],
                     robust=q["robust"],origin_robust=v["robust"],
                     introduced=int(q["harmed"] and not v["harmed"]),
                     flipped=int(q["harmed"] and v["gain"]),
                     delta=q["delta"]-v["delta"],old_change=q["old_us"]/v["old_us"],
                     new_change=q["new_us"]/v["new_us"])
        yield z


def main(root=RESULTS,dest=ROOT):
    artifacts=manifest(root)
    people={pr:int(t["author"]) for pr,t in revisions().items()}
    logs,checks,nodes,measured=[],[],[],[]
    for p in SELECT:
        for r in range(3):
            measured.extend(parse(root/"aten"/f"{p}-{r}.jsonl.gz",p,r,artifacts,logs,checks,nodes))
    assert len(logs)==1223*3 and len(measured)==len(logs)*2
    results=list(cells(measured))
    tables,strategies,policies=[],[],[]
    for (phase,pr),part in sorted(by(results,("phase","pr")).items()):
        for aligned in (False,True):
            panels=["dev","panel"]
            if pr==122970:
                panels+=["visible"]
            if pr==107287:
                panels+=["weighted"]
            for which in panels:
                g,queries=screen(part,which,people,aligned)
                tables.append(g)
                if not aligned and which in ("dev","panel") and g["primary"]:
                    strategies.extend(dict(**z,phase=phase,gate=which) for z in strategy_rows(g,queries))
    for phase in PHASES:
        for gate_name in ("dev","panel"):
            g=[x for x in tables if x["phase"]==phase and x["gate"]==gate_name and x["queries"]=="all"]
            st=[x for x in strategies if x["phase"]==phase and x["gate"]==gate_name]
            policies.extend(summarize(g,st,phase+"_"+gate_name))
    for tag,t in dict(records=logs,checks=checks,nodes=nodes,runs=measured,cells=results,
                      gates=tables,summary=list(rates(tables)),offsets=list(offsets(results)),
                      strategies=strategies,policies=policies).items():
        write_csv(dest/f"aten_{tag}.csv",t)
    print("ATen",len(results),"comparisons",sum(not q["valid"] for q in results),"invalid")
    for q in rates(tables):
        if q["phase"]=="graph" and q["subset"]=="all":
            print(q)


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("--smoke",type=Path)
    p.add_argument("--only",type=int,nargs="+")
    args=p.parse_args()
    if args.smoke:
        preflight(args.smoke,args.only or tuple(SELECT))
    else:
        main()
