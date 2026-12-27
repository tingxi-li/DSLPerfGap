"""L. Stand-alone prospective replay of K thresholds and six A–F policies."""
from argparse import ArgumentParser
from math import isclose
from pathlib import Path
from statistics import median

from .budget_replay import AUDIT,recover
from .build import RESULTS
from .ggml_report import gate
from .graph_report import ROOT,by
from .lanes_check import manifest,parse,preflight
from .lanes_design import PHASES,verify
from .lanes_evidence import DOCUMENTED,EVIDENCE,PUBLIC,restore
from .lanes_frame import SELECT,revisions
from .policies import COUNTS,POLICIES,strategy_rows,summarize
from .stats import write_csv

FROZEN={1:"minimum",2:"minimum",3:"minimum",5:"uniform"}
MISSING=("coverage","possible","not_selected","not_screened","stopped")


def confirm(q,part,phase):
    a,b,c=sorted(part,key=lambda z:z["run"])
    assert [v["run"] for v in (a,b,c)]==[0,1,2]
    ok=all(t["valid"] for t in part)
    z=dict(**q,phase=phase,valid=int(ok),seconds0=a["seconds"],timed=sum("ratio" in v for v in part))
    if not ok:
        return z
    assert z["timed"]==3
    lo=min(b["lo"],c["lo"])
    hi=max(b["hi"],c["hi"])
    floor=min(b["delta_lo"],c["delta_lo"])
    strict=min(b["strict_lo"],c["strict_lo"])
    stable=min(b["stable"],c["stable"])
    z.update(lower=lo,upper=hi,delta_lower=floor,strict_lo=strict,
             aa=max(abs(v["aa"]-1) for v in (b,c)),aa_harm=int(min(b["aalo"],c["aalo"])>1.20),
             alarm=int(a["ratio"]>1.20),harmed=int(lo>1.20),gain=int(hi<1/1.10),
             adjusted=int(strict>1.20),harm2=int(lo>1.20 and floor>2),stable=stable,
             robust=int(stable and lo>1.20 and strict>1.20 and floor>2))
    for k in ("ratio","old_us","new_us","delta"):
        z[k]=median(t[k] for t in part)
        for t in part:
            z[k+str(t["run"])]=t[k]
    return z


def cells(measurements):
    groups=by(measurements,("pr","index","phase"))
    for q in verify():
        for phase in PHASES:
            yield confirm(q,groups[q["pr"],q["index"],phase],phase)


def screen(group,which,people):
    first=group[0]
    p=first["pr"]
    assert first["index"]==0 and first["dev"] and all(t["pr"]==p for t in group)
    assert all(t["phase"]==first["phase"] for t in group)
    chosen=[t for t in group if t["dev" if which=="dev" else "panel"]]
    test=[t for t in group if t["core"] and not t["dev"]]
    assert chosen and len(test)==16 and not any(t["panel"] for t in test)
    ok=all(t["valid"] for t in chosen+test)
    base=[v for v in chosen for j in range(v["occurrences"] if which=="weighted" else 1)]
    out=dict(study="lanes",project="pytorch",pr=p,id=p,author=people[p],op=first["op"],gate=which,
             phase=first["phase"],evidence=EVIDENCE[p][0],public=int(p in PUBLIC),
             documented=int(p in DOCUMENTED),examples=len(chosen),weighted=len(base),
             n_held=len(test),complete=int(ok),primary=0,repeated=0,harm=None)
    if all(t["valid"] for t in chosen):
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
    for (phase,which),g in sorted(by(gates,("phase","gate")).items()):
        if which=="weighted":
            continue
        assert len(g)==7
        for label,part in (("all",g),("public",[x for x in g if x["public"]]),
                           ("documented",[x for x in g if x["documented"]]),
                           ("body",[x for x in g if x["evidence"]=="body"]),
                           ("proxy",[x for x in g if not x["public"]])):
            subset=[v for v in part if v["primary"]]
            yield dict(phase=phase,gate=which,subset=label,n=len(part),
                       valid=sum(v["complete"] for v in part),admitted=len(subset),
                       harmed=sum(v["harm"] for v in subset),repeated=sum(v["repeated"] for v in subset),
                       robust=sum(v["robust"] for v in subset),consistent=sum(v["consistent"] for v in subset),
                       harm_inputs=sum(v["harms"] for v in subset),queries_n=16*len(subset),
                       authors=len({v["author"] for v in subset}),ops=len({v["op"] for v in subset}))


def contrasts(rows,records):
    """Retain observed interventions only, including all negative controls."""
    labels={(x["pr"],x["phase"],restore(x)):x for x in rows}
    hashes={(x["pr"],x["index"],x["run"]):x["source"] for x in records}
    assert len(labels)==len(rows)
    for q in rows:
        p,phase,op=q["pr"],q["phase"],q["op"]
        job=restore(q)
        options=[]
        if job.layout!="aligned":
            options.append(("layout",job._replace(layout="aligned")))
        if op=="histc" and job.values!="wide":
            options.append(("content",job._replace(values="wide")))
        if op=="repeat" and job.values!="equal":
            options.append(("content",job._replace(values="equal")))
        if op in ("select","gather") and job.values in ("sorted","one"):
            options.append(("order" if job.values=="sorted" else "content",job._replace(values="uniform")))
        if op=="triangle" and job.params[2]:
            options.append(("inplace",job._replace(params=(*job.params[:2],0))))
        for kind,base in options:
            b=labels.get((p,phase,base))
            if b is None:
                continue
            same=all(hashes[p,b["index"],r]==hashes[p,q["index"],r] for r in range(3))
            if kind=="layout":
                assert same
            valid=int(q["valid"] and b["valid"])
            z=dict(pr=p,phase=phase,op=op,kind=kind,base=b["index"],index=q["index"],
                   before=b["stratum"],after=q["stratum"],shape=q["shape"],dtype=q["dtype"],
                   layout=q["layout"],values=q["values"],same_draw=int(same),valid=valid)
            if valid:
                z.update(base_ratio=b["ratio"],ratio=q["ratio"],base_harm=b["harmed"],
                         harmed=q["harmed"],base_gain=b["gain"],gain=q["gain"],
                         robust=q["robust"],introduced=int(q["harmed"] and not b["harmed"]),
                         flipped=int(q["harmed"] and b["gain"]),rescued=int(q["gain"] and b["harmed"]),
                         delta=q["delta"]-b["delta"],old_change=q["old_us"]/b["old_us"],
                         new_change=q["new_us"]/b["new_us"])
            yield z


def policies(g,queries):
    for s in strategy_rows(g,queries):
        out=dict(**s,gate=g["gate"],phase=g["phase"])
        if s["unit"]=="queries":
            t=recover(queries,s["policy"],s["budget"])
            assert all(isclose(s[f],t[f],abs_tol=1e-10) for f in AUDIT)
            out.update(t)
            out["transfer"]=int(s["policy"]==FROZEN[s["budget"]])
        yield out


def extras(items):
    if items[0]["unit"]!="queries":
        return {}
    assert len({x["transfer"] for x in items})==1
    return dict(transfer=items[0]["transfer"],**{k:sum(x[k] for x in items) for k in MISSING})


def main(root=RESULTS,dest=ROOT):
    builds=manifest(root)
    people={pr:int(t["author"]) for pr,t in revisions().items()}
    records,nodes,measured=[],[],[]
    for p in SELECT:
        for r in range(3):
            measured.extend(parse(root/"lanes"/f"{p}-{r}.jsonl.gz",p,r,builds,records,nodes))
    assert len(records)==3*804 and len(measured)==2*len(records)
    results=list(cells(measured))
    tables,strategies,summary=[],[],[]
    for (phase,pr),part in sorted(by(results,("phase","pr")).items()):
        for which in (("dev","panel","weighted") if pr==115013 else ("dev","panel")):
            g,queries=screen(part,which,people)
            tables.append(g)
            if g["primary"] and which!="weighted":
                strategies.extend(policies(g,queries))
    for phase in PHASES:
        for name in ("dev","panel"):
            g=[x for x in tables if x["phase"]==phase and x["gate"]==name]
            st=[x for x in strategies if x["phase"]==phase and x["gate"]==name]
            total=list(summarize(g,st,phase+"_"+name,extras))
            if st:
                assert len([x for x in total if x.get("transfer")])==len(COUNTS)
                assert {x["policy"] for x in total}==set(POLICIES)
            summary.extend(total)
    for tag,t in dict(records=records,nodes=nodes,runs=measured,cells=results,
                      gates=tables,summary=list(rates(tables)),contrasts=list(contrasts(results,records)),
                      strategies=strategies,policies=summary).items():
        write_csv(dest/f"lanes_{tag}.csv",t)
    print("L",len(results),"comparisons",sum(not q["valid"] for q in results),"invalid")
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
