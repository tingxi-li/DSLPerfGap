"""Reconstruct medians on nine independent document groups and check deployment trade-offs."""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
from statistics import median

from .build import RESULTS
from .graph_report import ROOT,by
from .stats import lower_rank,write_csv
from .warper_check import load,preflight
from .warper_design import KEYS,KS,REPS,STAGES,changes,contexts,spec

MARGINS=(1,2,5)


def comparators(k):
    for p in changes(k):
        for base in ("old","aa"):
            yield p,"new",base,f"{p}_new",f"{p}_{base}"
        yield p,"aa","old",f"{p}_aa",f"{p}_old"
    for base in ("old","aa","new"):
        yield 40941,"set",base,"40941_set",f"40941_{base}"


def events(c,items):
    for t in items:
        arms=t["samples"]
        for p,version,base,a,b in comparators(c["k"]):
            x,y=arms[b],arms[a]
            ratio=median(j/i for i,j in zip(x,y,strict=True))
            gap=median(j-i for i,j in zip(x,y,strict=True))
            yield dict(model=c["model"],context=c["context"],k=c["k"],pr=p,arm=version,base=base,phase=t["phase"],
                       run=c["run"],doc=t["doc"],ratio=ratio,delta=gap,old_us=median(x),new_us=median(y),
                       native_us=median(arms["native"]),wall_s=t["wall_s"])


def order_bounds(v):
    assert len(v)==REPS
    rank=lower_rank(REPS,1,.025)
    assert rank==2
    x=sorted(v)
    return x[rank-1],x[-rank],x[0],x[-1]


def summarize(rows):
    identity=("model","context","k","pr","arm","base","phase","run")
    for key,r in sorted(by(rows,identity).items()):
        assert sorted(q["doc"] for q in r)==list(range(REPS))
        row=dict(zip(identity,key))
        for f in ("old_us","new_us","native_us","delta","ratio"):
            values=[t[f] for t in r]
            row[f]=median(values)
            if f in ("ratio","delta"):
                lo,hi,mn,mx=order_bounds(values)
                row.update({f+"_lo":lo,f+"_hi":hi,f+"_min":mn,f+"_max":mx})
        yield row


def state(lo,hi,stable,margin=None):
    if not stable:
        return "unstable"
    if margin is None:
        if lo>1.20:
            return "loss"
        if hi<1/1.10:
            return "gain"
        return "unresolved"
    if lo>1+margin/100:
        return "loss"
    if hi<1-margin/100:
        return "gain"
    if lo>1-margin/100 and hi<1+margin/100:
        return "bounded"
    return "unresolved"


def decisions(series):
    for (key,kind,k,p,s),items in sorted(by(series,("model","context","k","pr","phase")).items()):
        group={(t["arm"],t["base"],t["run"]):t for t in items}
        assert len(group)==len(items)==(18 if p==40941 else 9)
        dup=[group["aa","old",r] for r in (1,2)]
        drift=max(abs(v["ratio"]-1) for v in dup)
        stable=(drift<.01 if s=="model" else
                all(1/1.05<=v["ratio"]<=1.05 or abs(v["delta"])<2 for v in dup))
        for arm,base in ([("new","old"),("set","old"),("set","new")] if p==40941 else [("new","old")]):
            refs=("old","aa") if base=="old" else ("new",)
            r=[group[arm,b,i] for b in refs for i in (1,2)]
            first=group[arm,base,0]
            point=[group[arm,base,i] for i in (1,2)]
            row=dict(**spec(key,kind,k),pr=p,phase=s,arm=arm,base=base,stable=int(stable),
                     aa_pct=100*drift,screen=first["ratio"],ratio1=point[0]["ratio"],ratio2=point[1]["ratio"],
                     **{f:median(q[f] for q in point) for f in ("old_us","new_us","native_us","delta","ratio")})
            row["pct"]=100*(row["ratio"]-1)
            for name,a,b in (("","lo","hi"),("all_","min","max")):
                low=min(t["ratio_"+a] for t in r)
                high=max(t["ratio_"+b] for t in r)
                slow=min(t["delta_"+a] for t in r)
                fast=max(t["delta_"+b] for t in r)
                label=state(low,high,stable,1 if s=="model" else None)
                row.update({name+j:v for j,v in dict(lo=low,hi=high,delta_lo=slow,delta_hi=fast,label=label,
                    loss2=int(label=="loss" and slow>2),gain2=int(label=="gain" and fast < -2)).items()})
                if s=="model":
                    for m in MARGINS:
                        row[name+"margin"+str(m)]=state(low,high,stable,m)
            yield row


def matched(entries):
    id_fields=("model","context","k","pr","arm","base")
    for values,r in sorted(by(entries,id_fields).items()):
        z={x["phase"]:x for x in r}
        assert len(r)==3 and set(z)==set(STAGES)
        net=z["model"]
        row=dict(zip(id_fields,values))
        row.update(batch=net["batch"],vocab=net["vocab"],prefix=net["prefix"])
        for s,x in z.items():
            row.update({s+"_"+f:x[f] for f in ("label","all_label","old_us","new_us","native_us","pct",
                "delta","lo","hi","aa_pct","stable","screen","loss2","gain2")})
            if s=="model":
                for m in MARGINS:
                    row["margin"+str(m)]=x["margin"+str(m)]
                continue
            # Event-context sensitivity. Sums of stage timings are not assumed exact.
            share=x["old_us"]/net["old_us"]
            forecast=100*x["delta"]/net["old_us"]
            row.update({s+"_share":share,s+"_forecast":forecast,s+"_residual":net["pct"]-forecast})
        yield row


def totals(rows):
    for (p,arm,base),seq in sorted(by(rows,("pr","arm","base")).items()):
        groups=[("all",seq)]
        for attr in ("context","model","batch","k"):
            groups.extend((f"{attr}={v}",g) for (v,),g in sorted(by(seq,(attr,)).items()))
        for label,xs in groups:
            out=dict(pr=p,arm=arm,base=base,subset=label,n=len(xs))
            for s in STAGES:
                for k in ("label","all_label"):
                    count=Counter(t[s+"_"+k] for t in xs)
                    for flag in ("gain","loss","bounded","unresolved","unstable"):
                        out[s+"_"+k+"_"+flag]=count[flag]
                out[s+"_median"]=median(t[s+"_pct"] for t in xs)
            for j in MARGINS:
                for flag in ("gain","loss","bounded","unresolved","unstable"):
                    out[f"margin{j}_{flag}"]=sum(t[f"margin{j}"]==flag for t in xs)
            for s in ("op","filter"):
                out[s+"_share"]=median(t[s+"_share"] for t in xs)
                out[s+"_mae"]=median(abs(t[s+"_residual"]) for t in xs)
                for sign in ("loss","gain"):
                    for result in ("gain","loss","bounded","unresolved","unstable"):
                        out[f"{s}_{sign}_model_{result}"]=sum(t[s+"_label"]==sign and t["model_label"]==result for t in xs)
            yield out


def tie_counts(points):
    for (key,kind,k),seq in sorted(by(points,("model","context","k")).items()):
        c=spec(key,kind,k)
        assert len(seq)==3*REPS
        from .warper_design import names
        for a in names(k):
            changed=[q for q in seq if not q[a+"_set"]]
            if all(t["valid"] for t in seq):
                assert all(q["added"] for q in changed)
            yield dict(**c,arm=a,n=len(seq),valid=min(t["valid"] for t in seq),
                       rows=len(seq)*c["batch"],tied_rows=sum(t["ties"] for t in seq),
                       more_rows=sum(t["added"] for t in seq),extra=sum(t["extra"] for t in seq),
                       groups_with_extra=sum(bool(q["added"]) for q in seq),different_set=len(changed),
                       different_order=sum(1-q[a+"_order"] for q in seq))


def main(root=RESULTS,dest=ROOT):
    statuses=[]
    quality=[]
    timing={}
    for c,checks,times in load(root/"warper",root=root):
        statuses.append(c)
        quality.extend(dict(model=c["model"],context=c["context"],k=c["k"],run=c["run"],
                            valid=c["valid"],**v) for v in checks)
        timing[c["model"],c["context"],c["k"],c["run"]]=times
    records=[]
    assert len(statuses)==3*len(KS)*sum(len(contexts(k)) for k in KEYS)
    for key,seq in sorted(by(statuses,("model","context","k")).items()):
        assert sorted(t["run"] for t in seq)==[0,1,2]
        if all(q["valid"] for q in seq):
            for t in seq:
                records.extend(events(t,timing[*key,t["run"]]))
    for _,g in by(quality,("model","context","run","doc")).items():
        assert len(g)==len(KS)
        for field in ("cache","logits","ids"):
            assert len({q[field] for q in g})==1
    for _,g in by(quality,("model","run","doc","k")).items():
        assert len({q["ids"] for q in g if q["context"]!="two"})==1
    for _,g in by(quality,("model","context","k")).items():
        assert len({q["ids"] for q in g})==3*REPS
    runs=list(summarize(records))
    outcomes=list(decisions(runs))
    paired=list(matched(outcomes))
    for suffix,items in dict(checks=statuses,documents=quality,ties=list(tie_counts(quality)),events=records,
                             runs=runs,decisions=outcomes,effects=paired,totals=list(totals(paired))).items():
        write_csv(dest/f"warper_{suffix}.csv",items)


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("--smoke",type=Path)
    p.add_argument("--model",choices=KEYS)
    a=p.parse_args()
    if a.smoke:
        preflight(a.smoke,[a.model] if a.model else KEYS)
    else:
        main()
