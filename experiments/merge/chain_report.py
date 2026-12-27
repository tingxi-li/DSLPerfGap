"""Q. Keep original and grouped regimes separate, including gate decisions."""
from argparse import ArgumentParser
from pathlib import Path
from statistics import median

from .build import RESULTS
from .chain_check import RECORDS,manifest,parse,preflight
from .chain_design import DESIGNS,PHASES
from .ggml_report import gate
from .graph_report import ROOT,by
from .lanes_report import confirm
from .stats import write_csv

ALL=("original",*PHASES)


def compare(runs):
    for (study,p,i,ph),part in sorted(by(runs,("study","pr","index","phase")).items()):
        a,b,c=sorted(part,key=lambda t:t["run"])
        q=dict(study=study,pr=p,index=i,op=a["op"],ip=a["ip"],dev=a["dev"])
        z=confirm(q,[dict(**v,seconds=0.) for v in part],ph)
        del z["seconds0"]
        if z["valid"]:
            z.update(distinct0=a["distinct"],coarse0=int(a["distinct"]<=3),
                     distinct=median(t["distinct"] for t in part),
                     order_gap=max(abs(t["old_first"]-t["new_first"]) for t in (b,c)),
                     sign_lo=min(b["sign_lo"],c["sign_lo"]),sign_hi=max(b["sign_hi"],c["sign_hi"]),
                     sign_harm=int(min(b["sign_lo"],c["sign_lo"])>1.20),
                     confirmed=int(z["alarm"] and z["harmed"]))
        yield z


def panel(xs):
    a,*held=sorted(xs,key=lambda z:z["index"])
    assert a["dev"] and a["index"]==0 and len(held)==16
    out=dict(study=a["study"],pr=a["pr"],phase=a["phase"],op=a["op"],
             complete=int(all(z["valid"] for z in xs)))
    if a["valid"]:
        for r in range(3):
            decision=gate([a["ratio"+str(r)]])
            out.update({"speed"+str(r):decision["speed"],"accepted"+str(r):decision["passed"]})
        out["anchor"]=int(out["accepted0"])
        out["repeat"]=int(out["anchor"] and out["accepted1"] and out["accepted2"])
    if out["complete"]:
        for f in ("alarm","harmed","confirmed","robust","harm2","sign_harm","aa_harm"):
            out[f]=sum(x[f] for x in held)
        out["worst"]=max(x["ratio"] for x in held)
        out["worst_index"]=max(held,key=lambda z:z["ratio"])["index"]
    return out


def join(cells):
    for (study,p,i),xs in sorted(by(cells,("study","pr","index")).items()):
        z={x["phase"]:x for x in xs}
        assert set(z)==set(ALL)
        q=z["original"]
        row=dict(study=study,pr=p,index=i,op=q["op"],dev=q["dev"],ip=q["ip"],valid=int(all(x["valid"] for x in xs)))
        for ph in ALL:
            if z[ph]["valid"]:
                for k in ("old_us","new_us","ratio","ratio0","delta","delta0","harmed","robust","gain",
                          "distinct","coarse0","stable","lower","upper","confirmed","alarm","sign_harm","harm2","aa_harm"):
                    row[ph+"_"+k]=z[ph][k]
        if row["valid"]:
            for left,right,k in (("original","cold1","rerun"),("cold1","warm1","warm"),
                                 ("cold1","cold16","chain"),("warm1","warm16","warm_chain")):
                row[k+"_shift"]=z[right]["ratio"]/z[left]["ratio"]
                row[k+"_alarm_changed"]=int(z[right]["alarm"]!=z[left]["alarm"])
                row[k+"_harm_changed"]=int(z[right]["harmed"]!=z[left]["harmed"])
        yield row


def aggregates(cells,panels):
    gates={(x["study"],x["pr"],x["phase"]):x for x in panels}
    for ph in ALL:
        for group in ("all","original_anchor","anchor","repeat"):
            for keep in ("all","same_input"):
                def eligible(x):
                    s,p=x["study"],x["pr"]
                    if keep=="same_input" and x["ip"]:
                        return False
                    t=gates[s,p,ph]
                    if not t["complete"] or x["dev"]:
                        return False
                    base=gates[s,p,"original"]
                    if group=="all":
                        return True
                    if group=="original_anchor":
                        return base["complete"] and base["anchor"]
                    return t[group]
                sample=[z for z in cells if z["phase"]==ph and eligible(z)]
                if not sample:
                    continue
                prs=by(sample,("study","pr"))
                row=dict(phase=ph,group=group,inputs=keep,n=len(sample),prs=len(prs),
                         distinct=median(t["distinct"] for t in sample),
                         coarse_alerts=sum(t["coarse0"] and t["alarm"] for t in sample),
                         small=sum(t["harmed"] and not t["harm2"] for t in sample),
                         low_delta=sum(t["harmed"] and t["delta"]<2 for t in sample),
                         excluded=sum(not z["valid"] for z in cells if z["phase"]==ph))
                for key in ("alarm","harmed","confirmed","robust","harm2","sign_harm","gain","aa_harm"):
                    row[key]=sum(t[key] for t in sample)
                    row[key+"_prs"]=sum(any(t[key] for t in g) for g in prs.values())
                yield row


def main(root=RESULTS,dest=ROOT):
    meta=manifest(root)
    checks,runs=[],[]
    for source in DESIGNS:
        for r in range(3):
            runs.extend(parse(root,root/"chain"/f"{source}-{r}.jsonl.gz",source,r,meta,checks))
    assert len(checks)==RECORDS*3 and len(runs)==len(checks)*len(ALL)
    assert sum(t["ip"] for t in checks)==3*9
    cells=list(compare(runs))
    panels=[panel(g) for k,g in sorted(by(cells,("study","pr","phase")).items())]
    combined=list(join(cells))
    summary=list(aggregates(cells,panels))
    for name,rows in dict(checks=checks,runs=runs,cells=cells,panels=panels,
                          combined=combined,summary=summary).items():
        write_csv(dest/f"chain_{name}.csv",rows)
    print("Q",len(combined),"original configurations",sum(not t["valid"] for t in combined),"invalid")
    for row in summary:
        if row["inputs"]==row["group"]=="all":
            print(row["phase"],row["n"],row["harmed"],row["harmed_prs"],row["robust_prs"])


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("--smoke",type=Path)
    p.add_argument("--only",choices=DESIGNS,nargs="+")
    args=p.parse_args()
    if args.smoke:
        preflight(args.smoke,args.only or tuple(DESIGNS))
    else:
        main()
