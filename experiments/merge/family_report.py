"""K2c. Cluster full forwards and within-block layout-by-revision interactions."""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
from statistics import median

from .aten_check import manifest
from .build import RESULTS
from .family_check import AX,MEASURES,candidates,parse
from .family_design import ARMS,ENDPOINTS,MARGINS,activation
from .family_frame import selected
from .flat_assets import BATCHES,REPS
from .flat_design import CHANGE
from .flat_results import one,triple
from .graph_report import ROOT,by
from .stats import write_csv
from .zoo_report import percentile


def preflight(folder):
    builds=manifest(RESULTS)[CHANGE]
    for k in selected():
        t,c,_,_=parse(folder/f"{k}-0.jsonl.gz",k,0,builds,True)
        print(k,[(q["batch"],q["total"],q["changed"]) for q in t if q["arm"]=="p_new"],
              "nominal",sum(v["valid"] for v in c),len(c))


def eligibility(accuracy):
    for key,group in sorted(by(accuracy,(*AX,"arm")).items()):
        z=dict(zip((*AX,"arm"),key))
        assert len(group)==3*REPS and {(q["run"],q["request"]) for q in group}=={
            (i,j) for i in range(3) for j in range(REPS)}
        z.update(n=len(group),examples=len(group)*z["batch"])
        for k in ("valid","native","strict","stock_layout","argmax","stock_class","native_class",
                  "exact","native_exact","stock"):
            z[k]=sum(x[k] for x in group)
        for k in ("own_max","stock_max","native_max","relative"):
            z[k]=max(x[k] for x in group)
        z.update(usable=int(z["valid"]==z["n"]),cross=int(z["native"]==z["stock_layout"]==z["valid"]==z["n"]))
        yield z


def map_paths(traces):
    out={}
    for key,group in sorted(by(traces,(*AX,"arm")).items()):
        triple(group)
        path=one(group,("sites","active","inactive","postmod","observed","total","changed","new",
                        "moments","affine","vector"))
        path["same"]=min(int(q["same"]) for q in group)
        path["missing"]=max(q["missing"] for q in group)
        out[key]=path
    return out


def settings(stamps):
    counters=Counter(q[0] for q in stamps)
    assert all(counters[m]==len(BATCHES)*len(ARMS) for m in selected())
    for m,g in selected().items():
        for b in BATCHES:
            p=stamps[m,b,"p_new"]
            native=stamps[m,b,"n_new"]
            assert native["changed"]==stamps[m,b,"p_mix"]["changed"]==0
            yield dict(model=m,arch=g["arch"],positive=g["positive"],batch=b,
                       predicted=int(g["exposed"]),sites=p["sites"],active=p["active"],total=p["total"],
                       measured=p["changed"],offset=p["observed"],changed=int(p["changed"]>0),
                       extra=p["moments"]-stamps[m,b,"p_old"]["moments"],
                       packed_vector=p["vector"],native_vector=native["vector"],
                       same=min(stamps[m,b,a]["same"] for a in ARMS),
                       missing=max(stamps[m,b,a]["missing"] for a in ARMS))


def aggs(rows,interaction=False):
    key=(*AX,"contrast") if interaction else (*AX,"base","arm")
    for t,items in sorted(by(rows,(*key,"run")).items()):
        z=dict(zip((*key,"run"),t))
        assert sorted(q["request"] for q in items)==list(range(REPS))
        terms=("delta",) if interaction else ("delta","ratio")
        for k in terms:
            v=[x[k] for x in items]
            s=percentile(v)
            z.update({k:s["ratio"],k+"_lo":s["lo"],k+"_hi":s["hi"],k+"_min":min(v),k+"_max":max(v)})
        if not interaction:
            z.update(old_us=median(q["old_us"] for q in items),new_us=median(q["new_us"] for q in items))
        z.update(aa_packed=median(q["aa_packed"] for q in items),aa_native=median(q["aa_native"] for q in items))
        yield z


def classify(valid,stable,lo,hi,margin):
    if not valid:
        return "ineligible"
    if not stable:
        return "unstable"
    if lo>1+margin:
        return "slower"
    if hi<1-margin:
        return "faster"
    if lo>=1-margin and hi<=1+margin:
        return "inside"
    return "unresolved"


def summaries(conditions,quality,runs,interaction=False):
    key=(*AX,"contrast") if interaction else (*AX,"base","arm")
    ref={tuple(q[k] for k in AX):q for q in conditions}
    checks={tuple(q[k] for k in (*AX,"arm")):q for q in quality}
    for tags,v in sorted(by(runs,key).items()):
        first,x,y=triple(v)
        hold=(x,y)
        meta=ref[tags[:2]]
        out=dict(zip(key,tags))
        if interaction:
            endpoints={"pr":("n_old","n_new","p_old","p_new"),"aa":("n_old","n_aa","p_old","p_aa"),
                       "mix":("n_old","n_new","p_old","p_mix")}[out["contrast"]]
        else:
            endpoints=(out["base"],out["arm"])
        layouts={activation(s) for s in endpoints}
        required="cross" if len(layouts)>1 else "usable"
        qa=[checks[(*tags[:2],a)] for a in endpoints]
        ok=min(z[required] for z in qa)
        aa=max(abs(q["aa_"+layout]-1) for q in hold for layout in layouts)
        stable=int(aa<.01)
        out.update(arch=meta["arch"],positive=meta["positive"],measured=meta["measured"],total=meta["total"],
                   valid=ok,strict=int(all(q["strict"]==q["n"] for q in qa)),stable=stable,aa=aa,
                   same_top=int(all(q["argmax"]==q["examples"] for q in qa)),
                   native_top=int(all(q["native_class"]==q["examples"] for q in qa)))
        for col in (("delta",) if interaction else ("ratio","delta","old_us","new_us")):
            out[col]=median(z[col] for z in hold)
            for q in (first,x,y):
                out[col+str(q["run"])]=q[col]
            if col in ("ratio","delta"):
                out[col+"_lower"]=min(q[col+"_lo"] for q in hold)
                out[col+"_upper"]=max(q[col+"_hi"] for q in hold)
                out[col+"_min"]=min(q[col+"_min"] for q in hold)
                out[col+"_max"]=max(q[col+"_max"] for q in hold)
        if interaction:
            out.update(direction="ineligible" if not ok else "unstable" if not stable else
                       "positive" if out["delta_lower"]>0 else "negative" if out["delta_upper"]<0 else "unresolved",
                       all_above=int(ok and stable and out["delta_min"]>0))
        else:
            for j,margin in enumerate(MARGINS):
                reason=classify(ok,stable,out["ratio_lower"],out["ratio_upper"],margin)
                out["direction"+(str(int(100*margin)) if j else "")]=reason
                out["all_over"+str(int(100*margin))]=int(reason=="slower" and out["ratio_min"]>1+margin)
                out["all_under"+str(int(100*margin))]=int(reason=="faster" and out["ratio_max"]<1-margin)
        yield out


def panels(settings,results,deltas):
    pairs={(q["model"],q["batch"],q["base"],q["arm"]):q for q in results}
    changes={(q["model"],q["batch"],q["contrast"]):q for q in deltas}
    for q in settings:
        k=(q["model"],q["batch"])
        a=dict(q)
        for name,base,arm in (("native","n_old","n_new"),("packed","p_old","p_new"),
                              ("mixed","p_old","p_mix"),("restore","p_new","p_mix"),("pack_cost","n_old","p_old")):
            t=pairs[(*k,base,arm)]
            for col in ("old_us","ratio","ratio_lower","ratio_upper","direction","direction2","direction5",
                        "delta","valid","stable","aa","strict","same_top","all_over1","all_under1"):
                a[name+"_"+col]=t[col]
        for name in MEASURES:
            t=changes[(*k,name)]
            for col in ("delta","delta_lower","delta_upper","direction","valid","stable","all_above"):
                a[name+"_"+col]=t[col]
        yield a


def aggregates(panel):
    for k,rows in sorted(by(panel,("batch","positive")).items()):
        for measure in ("native","packed","mixed","restore","pack_cost","pr","aa","mix"):
            path=measure in MEASURES
            suffixes=("",) if path else ("","2","5")
            for size in suffixes:
                col=measure+"_direction"+size
                n=Counter(q[col] for q in rows)
                fields=("positive","negative") if path else ("slower","inside","faster")
                valid=[q for q in rows if q[measure+"_valid"] and q[measure+"_stable"]]
                yield dict(batch=k[0],exposed=int(k[1]),metric=measure,
                           threshold=0 if path else int(size or 1),n=len(rows),
                           valid_stable=len(valid),ineligible=n["ineligible"],unstable=n["unstable"],
                           unresolved=n["unresolved"],**{v:n[v] for v in fields},
                           all_above=sum(q[measure+"_all_above"] for q in rows) if path else None,
                           median_delta=median(z[measure+"_delta"] for z in valid) if valid else None)


def matched(panel):
    for (group,b),rows in sorted(by([dict(z,id=z["model"][:-1]) for z in panel],("id","batch")).items()):
        pairs={v["positive"]:v for v in rows}
        a=pairs["1"]
        if "0" not in pairs:
            yield dict(group=group,batch=b,exposed=a["model"],paired=0)
            continue
        c=pairs["0"]
        yield dict(group=group,batch=b,exposed=a["model"],paired=1,control=c["model"],
                   valid=min(a["pr_valid"],c["pr_valid"]),stable=min(a["pr_stable"],c["pr_stable"]),
                   positive_us=a["pr_delta"],negative_us=c["pr_delta"],difference=a["pr_delta"]-c["pr_delta"],
                   positive_n=a["measured"],negative_n=c["measured"],
                   positive_status=a["packed_direction"],negative_status=c["packed_direction"])


def main(root=RESULTS,dest=ROOT):
    chosen=list(candidates(dest))
    builds=manifest(root)[CHANGE]
    parts=[[],[],[],[]]
    for model in selected():
        for r in range(3):
            for out,part in zip(parts,parse(root/"family"/f"{model}-{r}.jsonl.gz",model,r,builds),strict=True):
                out.extend(part)
    traces,accuracy,performance,deltas=parts
    assert len(traces)==42*3*len(ARMS)
    assert len(accuracy)==len(traces)*REPS
    assert len(performance)==len(ENDPOINTS)*42*3*REPS and len(deltas)==len(MEASURES)*42*3*REPS
    grid=list(settings(map_paths(traces)))
    qa=list(eligibility(accuracy))
    runs=list(aggs(performance))
    changes=list(aggs(deltas,True))
    model=list(summaries(grid,qa,runs))
    diff=list(summaries(grid,qa,changes,True))
    panel=list(panels(grid,model,diff))
    tables=dict(cohort=chosen,paths=traces,checks=accuracy,forward=performance,paired=deltas,settings=grid,
                numeric=qa,runs=runs,contrast_runs=changes,models=model,contrasts=diff,panel=panel,
                aggregates=list(aggregates(panel)),matched=list(matched(panel)))
    for name,rows in tables.items():
        assert rows
        write_csv(dest/f"family_{name}.csv",rows)
        print(name,len(rows))


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("--smoke",type=Path)
    args=p.parse_args()
    if args.smoke:
        preflight(args.smoke)
    else:
        main()
