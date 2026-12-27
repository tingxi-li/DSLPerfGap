"""M. A separate single-author cohort with example, proxy and overlap audits."""
from argparse import ArgumentParser
from dataclasses import replace
from pathlib import Path

from .build import RESULTS
from .ggml_report import gate
from .graph_report import ROOT,by
from .lanes_report import confirm,extras,policies
from .lm_check import TOTAL,manifest,parse,preflight
from .lm_design import PANEL,PHASES,restore,verify
from .lm_frame import OPS,revisions
from .policies import COUNTS,summarize
from .stats import write_csv


def screen(group,which):
    first=group[0]
    p=first["pr"]
    op=first["op"]
    intent=which=="dev"
    assert first["dev"] and first["index"]==0
    assert all(v["pr"]==p and v["phase"]==first["phase"] for v in group)
    selected=[z for z in group if z[which]]
    held=[z for z in group if z["core"] and not z["dev"]]
    assert (len(selected)==1 if intent else len(selected)>1)
    assert len(held)==16 and all(not v["panel"] for v in held)
    valid=all(t["valid"] for t in selected+held)
    scope=int(intent or op!="sample")
    tier=("timer input" if first["panel"] else "intent proxy") if intent else PANEL[op]
    out=dict(study="lm",pr=p,id=p,project="lmdeploy",author=revisions()[p]["account"],
             op=op,phase=first["phase"],gate=which,in_scope=scope,evidence=tier,n_selected=len(selected),
             n_held=16,complete=int(valid),primary=0,repeated=0,harm=None)
    if all(t["valid"] for t in selected):
        for r in range(3):
            rates=gate([v["ratio"+str(r)] for v in selected])
            out.update({k+str(r):x for k,x in rates.items()})
        out["primary"]=int(scope and valid and out["passed0"])
        out["repeated"]=int(out["primary"] and out["passed1"] and out["passed2"])
        out.update(menu_harm=sum(v["harmed"] for v in selected),menu_gain=sum(v["gain"] for v in selected))
    if valid:
        harm=sum(v["harmed"] for v in held)
        robust=sum(v["robust"] for v in held)
        top=max(held,key=lambda v:v["ratio"])
        out.update(harm=int(bool(harm)),harms=harm,gains=sum(t["gain"] for t in held),
                   robust=int(bool(robust)),consistent=int(out["repeated"] and robust>0),robust_inputs=robust,
                   worst=top["ratio"],worst_index=top["index"],alarms=sum(q["alarm"] for q in held),
                   aa_harm=sum(x["aa_harm"] for x in held),adjusted=int(any(v["adjusted"] for v in held)),
                   floor=int(any(v["harm2"] for v in held)))
    return out,held


def rates(gates):
    for (ph,gate),items in sorted(by(gates,("phase","gate")).items()):
        valid=[v for v in items if v["in_scope"]]
        assert len(valid)==(8 if gate=="dev" else 7)
        for label,g in (("all",valid),("timer",[v for v in valid if "timer" in v["evidence"]]),
                        ("proxy",[v for v in valid if "proxy" in v["evidence"]]),
                        ("fixture",[v for v in valid if v["evidence"] in set(PANEL.values())-{"source timer"}])):
            if not g:
                continue
            x=[q for q in g if q["primary"]]
            yield dict(phase=ph,gate=gate,subset=label,n=len(g),complete=sum(v["complete"] for v in g),
                       admitted=len(x),repeated=sum(v["repeated"] for v in x),harms=sum(v["harm"] for v in x),
                       robust=sum(v["robust"] for v in x),consistent=sum(v["consistent"] for v in x),
                       paths=len({v["op"] for v in x}),affected=len({v["op"] for v in x if v["harm"]}),
                       total=16*len(x),harm_inputs=sum(v["harms"] for v in x))


def overlap(cells,records):
    index={(q["pr"],q["phase"],q["params"]):q for q in cells}
    hashes={(q["pr"],q["run"],q["index"]):q["input"] for q in records}
    for x in cells:
        prev={4529:3356,4153:3814}.get(x["pr"])
        if prev is None:
            continue
        y=index.get((prev,x["phase"],x["params"]))
        if not y:
            continue
        assert all(hashes[prev,i,y["index"]]==hashes[x["pr"],i,x["index"]] for i in range(3))
        item=dict(op=x["op"],phase=x["phase"],prior=prev,pr=x["pr"],params=x["params"],
                  previous_index=y["index"],index=x["index"],same_inputs=1,
                  both_held=int(1<=x["index"]<=16 and 1<=y["index"]<=16),
                  valid=int(x["valid"] and y["valid"]))
        if item["valid"]:
            for prefix,q in (("prior_",y),("",x)):
                item.update({prefix+k:q[k] for k in ("ratio","delta","harmed","gain","robust")})
            item.update(reversal=int((x["harmed"] and y["gain"]) or (y["harmed"] and x["gain"])),
                        repeat_harm=int(x["harmed"] and y["harmed"]))
        yield item


def contrasts(cells,records):
    index={(q["pr"],q["phase"],restore(q)):q for q in cells}
    meta={(q["pr"],q["run"],q["index"]):q for q in records}
    for q in cells:
        x=restore(q)
        p,op,ph=q["pr"],q["op"],q["phase"]
        choices=[]
        if op=="rms" and x.layout!="dense":
            choices.append(("layout",replace(x,layout="dense")))
        if op=="rms" and x.residual:
            choices.append(("residual",replace(x,residual=0)))
        if x.layout=="bhsd":
            choices.append(("layout",replace(x,layout="bshd")))
        if op=="prefill" and x.layout=="shd":
            choices.append(("layout",replace(x,layout="hsd")))
        if op=="prefill" and not x.causal:
            choices.append(("causality",replace(x,causal=1)))
        if op=="expert" and x.values!="uniform":
            choices.append(("traffic",replace(x,values="uniform")))
        if op=="sample" and x.values in ("front","tail"):
            choices.append(("distribution",replace(x,values="flat")))
        if op=="fill" and x.bits==4:
            choices.append(("precision",replace(x,bits=8)))
        for kind,u in choices:
            base=index.get((p,ph,u))
            if not base:
                continue
            key="reference" if kind=="layout" and op in ("decode","prefill") else "input"
            same=all(meta[p,r,q["index"]][key]==meta[p,r,base["index"]][key] for r in range(3))
            if kind=="layout":
                assert same
            t=dict(op=op,pr=p,phase=ph,kind=kind,value=x.values if kind in ("traffic","distribution") else x.layout,
                   base=base["index"],index=q["index"],matched=key,equal=int(same),
                   valid=int(base["valid"] and q["valid"]))
            if t["valid"]:
                t.update(base_ratio=base["ratio"],ratio=q["ratio"],base_harm=base["harmed"],harm=q["harmed"],
                         base_gain=base["gain"],gain=q["gain"],before=base["delta"],after=q["delta"],
                         old_factor=q["old_us"]/base["old_us"],new_factor=q["new_us"]/base["new_us"],
                         reversed=int((q["harmed"] and base["gain"]) or (base["harmed"] and q["gain"])))
            yield t


def main(root=RESULTS,dest=ROOT):
    builds=manifest()
    records,nodes,checks,runs=[],[],[],[]
    for p in OPS:
        for r in range(3):
            runs.extend(parse(root/"lm"/f"{p}-{r}.jsonl.gz",p,r,builds,records,nodes,checks))
    assert len(records)==3*TOTAL and len(runs)==len(records)*2
    groups=by(runs,("pr","index","phase"))
    cells=[confirm(t,groups[t["pr"],t["index"],ph],ph) for t in verify() for ph in PHASES]
    tables,strategies,summary=[],[],[]
    for (ph,p),part in sorted(by(cells,("phase","pr")).items()):
        for which in ("dev","panel"):
            status,queries=screen(part,which)
            tables.append(status)
            if status["primary"]:
                strategies.extend(policies(status,queries))
    for ph in PHASES:
        for which in ("dev","panel"):
            selected=[q for q in tables if q["gate"]==which and q["phase"]==ph]
            s=[q for q in strategies if q["gate"]==which and q["phase"]==ph]
            t=list(summarize(selected,s,ph+"_"+which,extras))
            if t:
                assert sum(bool(z.get("transfer")) for z in t)==len(COUNTS)
            summary.extend(t)
    overlaps=list(overlap(cells,records))
    assert sum(x["both_held"] for x in overlaps)==64
    for name,z in dict(records=records,nodes=nodes,checks=checks,runs=runs,cells=cells,gates=tables,
                       summary=list(rates(tables)),strategies=strategies,policies=summary,overlap=overlaps,
                       contrasts=list(contrasts(cells,records))).items():
        write_csv(dest/f"lm_{name}.csv",z)
    print("M",len(cells),"timing contrasts",sum(not q["valid"] for q in cells),"invalid")
    for q in rates(tables):
        if q["phase"]=="graph" and q["subset"]=="all":
            print(q)


if __name__=="__main__":
    cli=ArgumentParser()
    cli.add_argument("--smoke",type=Path)
    cli.add_argument("--only",type=int,nargs="+",choices=OPS)
    args=cli.parse_args()
    if args.smoke:
        preflight(args.smoke,args.only or tuple(OPS))
    else:
        main()
