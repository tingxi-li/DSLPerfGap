"""Evaluate new requests against the frozen rollouts, retaining all failed checks."""
from collections import Counter
from statistics import median

import numpy as np

from .build import RESULTS
from .design import read
from .graph_report import ROOT,STUDIES,by,cluster,extract,process,checks_table
from .position import BASELINES,block_estimates,classify
from .rollout_design import (COMPARE,FIELDS,INPUT,MODELS,PERFORMANCE,SCOPES,
                             audit_batches,plans,selection,sites)
from .stats import data,write_csv

STUDIES["rollout"]=STUDIES["sites"]


def check_design(raw,smoke=False):
    assert raw[1]["smoke"]==smoke
    for rec in raw:
        if rec["kind"]=="trace":
            key=tuple(rec[k] for k in FIELDS)
            assert rec["plan"]==plans(key,rec["order"],rec["signatures"])
            assert rec["n"]==len(rec["order"])
        if rec["kind"]=="requests":
            batch="seeds" if rec["model"]=="unet" else "image_ids"
            ordered=rec[batch]
            recorded=sorted([x for x in read(INPUT) if all(str(rec[k])==x[k] for k in (*FIELDS,"run"))],
                            key=lambda r:int(r["request"]))
            assert len(ordered)==len(recorded)==6
            for v,r in zip(ordered,recorded,strict=True):
                ids=v if isinstance(v,list) else [v]
                assert " ".join(map(str,ids))==r["labels"]


def estimates(raw,a,b,ref,interaction=False):
    if interaction:
        return (raw["both"]-raw[a]-raw[b])+raw[ref]
    return raw[b]-raw[ref if a=="old" else a]


def rows(raw,meta,stats,configs):
    """All scopes, equal-budget contrasts and union residual for each fold."""
    sets=selection(configs)
    assert len(raw)==18
    times=sorted(raw,key=lambda r:(r["run"],r["request"]))
    assert [(x["run"],x["request"]) for x in times]==[(r,j) for r in range(3) for j in range(6)]
    assert all(x["inner"]==1 and set(x["samples"])=={*SCOPES,"old","aa","stock"} for x in times)
    order={k:(k,sets[k]) for k in SCOPES}
    values=block_estimates({k:[[r["samples"][k] for r in times[i:i+6]] for i in range(0,18,6)]
                            for k in times[0]["samples"]},order)
    valid={k:min(q["valid"] for q in items) for (k,),items in by(stats,("arm",)).items()}
    stable=all(abs(x["ratio"]-1)<.01 for x in stats if x["arm"]=="aa")
    def predict(p):
        return sum(configs[j]["delta0"] for j in sets[p]) if p!="old" else 0.
    contrast=[("rollout","old",a) for a in SCOPES]+[("placement",a,b) for a,b in COMPARE]
    contrast.append(("interaction","small","wide"))
    for kind,a,b in contrast:
        inter=kind=="interaction"
        invalid=not all(valid.get(k,1) for k in (a,b,"aa",*(["both"] if inter else [])))
        fit=min(c["valid"] for c in configs)
        adaptive=bool(set((a,b))&set(PERFORMANCE))
        status="invalid" if invalid else "no_screen" if adaptive and not fit else "unstable" if not stable else ""
        data_rows={}
        for den in BASELINES:
            change=estimates(values,a,b,den,inter)
            pct=100*change/values[den]
            for trial in (0,1,2):
                values_pp=np.median(pct[trial],axis=-1)
                center,lo,hi=cluster(values_pp)
                us=float(np.median(np.median(change[trial],axis=-1)))
                data_rows[den,trial]=(center,lo,hi,us)
        old_us=float(np.median([np.median(np.median(v,axis=-1)) for v in values["old"]]))
        low=min(x[1] for x in data_rows.values())
        high=max(x[2] for x in data_rows.values())
        first=[data_rows["old",r][0] for r in range(3)]
        actual=median(first)
        if a=="old":
            for q in stats:
                if q["arm"]==b:
                    assert abs(first[q["run"]]-100*(q["ratio"]-1))<1e-8
        out=dict(**meta,kind=kind,a=a,b=b,k=len(sets.get(a,[])),l=len(sets[b]),valid=int(not invalid),
                 stable=int(stable),screen=fit,old_us=old_us,median_us=median(data_rows["old",r][3] for r in range(3)),
                 pp=actual,lower=low,upper=high,material=status or classify(low,high,1),
                 half_band=status or classify(low,high,.5))
        if fit:
            prediction=0. if inter else predict(b)-predict(a)
            out.update(predicted_us=prediction,predicted_pp=100*prediction/old_us,
                       error_pp=actual-100*prediction/old_us)
        for (den,r),entry in data_rows.items():
            out.update({f"{den}_{k}{r}":x for k,x in zip(("pp","lo","hi","us"),entry)})
        yield out


def main(root=RESULTS,dest=ROOT):
    print("new input batches",audit_batches())
    requests,tr,checks,times=[],[],[],[]
    for name in MODELS:
        for r in range(3):
            raw=data(root/"rollout"/f"{name}-{r}.jsonl.gz")
            check_design(raw)
            extract("rollout",raw,requests,checks,tr)
            times.extend(x for x in raw if x["kind"]=="time")
    p=list(process(requests,"rollout"))
    groups=by(times,FIELDS)
    scores=by(p,FIELDS)
    assert groups.keys()==sites().keys()==scores.keys() and len(groups)==8
    assert len(tr)==24
    detail=[]
    summary=[]
    for key,cfg in sites().items():
        meta=dict(zip(FIELDS,key))
        res=list(rows(groups[key],meta,scores[key],cfg))
        detail.extend(res)
        entry=dict(**meta,n=len(cfg),fixed_k=len(selection(cfg)["early"]))
        for x in res:
            k=x["b"] if x["kind"]=="rollout" else x["kind"] if x["kind"]=="interaction" else x["a"]+"_to_"+x["b"]
            entry[k]=x["pp"]
            entry[k+"_label"]=x["material"]
        entry["bigger"]=int(abs(entry["small_to_wide"])>abs(entry["early_to_late"]))
        summary.append(entry)
    assert len(detail)==128
    for name,records in (("runs",p),("checks",list(checks_table(checks,"rollout"))),
                         ("effects",detail),("decisions",summary)):
        write_csv(dest/f"rollout_{name}.csv",records)
    print("decisions",len(detail),Counter(x["material"] for x in detail))


if __name__=="__main__":
    main()
