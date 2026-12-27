"""Retrospective transfer of tests between changes to one operation."""
from itertools import combinations
from math import isclose

import numpy as np

from .build import HERE
from .design import read
from .graph_report import ROOT,by
from .policies import COUNTS,POLICIES,first_alarms,uniform_count
from .stats import write_csv

COHORTS={"ort":"ort_revisions.csv","aten":"aten_revisions.csv","lm":"lm_pairs.csv"}
FIELDS={
    "ort":("shape","out","extra","opt","dtype","dist","offset"),
    "aten":("m","n","dtype","layout","spatial","groups","values","xoff","woff","boff"),
    "lm":("params",),
}


def population(frame):
    series=by(read(HERE/COHORTS[frame]),("op",))
    for (name,),seq in sorted(series.items()):
        ordered=sorted(seq,key=lambda t:t["date"])
        assert len({u["date"] for u in ordered})==len(ordered)
        for i,j in combinations(range(len(ordered)),2):
            a,b=ordered[i],ordered[j]
            yield dict(cohort=frame,op=name,prev=a["pr"],pr=b["pr"],adjacent=int(j-i==1),
                       old_date=a["date"],date=b["date"],prev_url=a["url"],url=b["url"])


def menu(rows,fields):
    x={tuple(t[k] for k in fields):t for t in rows}
    assert len(rows)==len(x)==16
    return x


def overlap(pairs):
    assert pairs
    def n(side,flag):
        return sum(int(p[side][flag]) for p in pairs)
    shared=sum(int(x["harmed"])*int(y["harmed"]) for x,y in pairs)
    strict=sum(int(x["robust"])*int(y["robust"]) for x,y in pairs)
    hg=sum(int(x["harmed"])*int(y["gain"]) for x,y in pairs)
    gh=sum(int(x["gain"])*int(y["harmed"]) for x,y in pairs)
    a,b=n(0,"harmed"),n(1,"harmed")
    return dict(n=len(pairs),prev_harm=a,harm=b,prev_strict=n(0,"robust"),strict=n(1,"robust"),
                prev_gain=n(0,"gain"),gain=n(1,"gain"),same=shared,strict_same=strict,
                neither=len(pairs)-a-b+shared,slow_fast=hg,fast_slow=gh,opposite=hg+gh)


def history_order(pairs):
    return sorted(range(len(pairs)),key=lambda i:(-int(pairs[i][0]["harmed"]),
                  -float(pairs[i][0]["lower"]),int(pairs[i][0]["index"])))


def policies(pairs):
    past=history_order(pairs)
    y=[u for t,u in pairs]
    costs=[float(t["seconds0"]) for t in y]
    harms=[int(t["harmed"]) for t in y]
    alerts=[int(t["alarm"]) for t in y]
    older=sum(int(u["harmed"]) for u,_ in pairs)
    for policy in ("history",*POLICIES):
        if policy not in ("uniform","history"):
            order=sorted(range(len(pairs)),key=lambda i:int(y[i][policy]))
            assert [int(y[i][policy]) for i in order]==list(range(1,len(y)+1))
        else:
            order=past
        for budget in (*COUNTS,"prior_count"):
            count=older if budget=="prior_count" else budget
            if policy=="uniform":
                values=uniform_count(alerts,harms,costs,count)
                first=""
            else:
                values=first_alarms(np.array([order]),alerts,harms,costs,"queries",count)
                first="|".join(str(y[i]["index"]) for i in order[:count])
            yield dict(policy=policy,budget=budget,count=count,target_order=first,**values)


def cases(frame,dest,comparisons,cells,ranked):
    inputs=read(dest/(frame+"_cells.csv"))
    gates=read(dest/(frame+"_gates.csv"))
    gates=[t for t in gates if t["gate"]=="dev" and t.get("queries","all")=="all"]
    gate={(t["phase"],t["pr"]):t for t in gates}
    assert len(gates)==len(gate)
    held=[t for t in inputs if t["core"]=="1" and t["dev"]=="0" and t.get("relation","primary")=="primary"]
    lookup={k:menu(group,FIELDS[frame]) for k,group in by(held,("phase","pr")).items()}
    assert set(gate)==set(lookup)
    if frame=="lm":
        evidence={(q["phase"],q["pr"],q["previous_index"],q["index"]) for q in read(dest/"lm_overlap.csv")
                  if q["same_inputs"]==q["both_held"]=="1"}
    name="ort_strategy" if frame=="ort" else frame+"_strategies"
    ref={(v["pr"],v["phase"],v["policy"],v["budget"]):v for v in read(dest/(name+".csv"))
         if v["unit"]=="queries" and v.get("gate","dev")=="dev"}
    for pair in population(frame):
        for ph in ("graph","direct"):
            p,r=pair["prev"],pair["pr"]
            a,b=lookup[ph,p],lookup[ph,r]
            keys=sorted(set(a)&set(b))
            pairs=[(a[k],b[k]) for k in keys]
            if frame=="lm":
                assert all((ph,r,x["index"],y["index"]) in evidence for x,y in pairs)
            complete=int(gate[ph,p]["complete"]) and int(gate[ph,r]["complete"])
            meta=dict(**pair,phase=ph,matched=len(keys),prev_pass=int(gate[ph,p]["primary"]),
                      admitted=int(gate[ph,r]["primary"]),both_valid=int(complete),
                      eligible=int(complete and len(keys)==16))
            if not meta["eligible"]:
                comparisons.append(meta)
                continue
            assert all(x["valid"]==y["valid"]=="1" for x,y in pairs)
            stats=overlap(pairs)
            assert int(stats["harm"]>0)==int(gate[ph,r]["harm"])
            assert int(stats["prev_harm"]>0)==int(gate[ph,p]["harm"])
            part=dict(**meta,**stats)
            comparisons.append(part)
            for i,j in enumerate(history_order(pairs)):
                x,y=pairs[j]
                fields=("index","ratio","lower","upper","harmed","gain","robust")
                cells.append(dict(**meta,rank=i+1,**{"earlier_"+k:x[k] for k in fields},
                                  **{k:y[k] for k in fields},alarm=y["alarm"],ratio0=y["ratio0"]))
            for score in policies(pairs):
                if meta["admitted"] and score["policy"]!="history" and score["budget"] in COUNTS:
                    expected=ref[r,ph,score["policy"],str(score["budget"])]
                    assert all(isclose(float(expected[f]),float(score[f]),abs_tol=1e-9)
                               for f in ("hit","located","cases","seconds","unconfirmed"))
                ranked.append(dict(**part,**score))


def summarize(data):
    metrics=("alarm","hit","located","miss","unconfirmed","false","seconds","cases")
    for (phase,method,k),group in sorted(by(data,("phase","policy","budget_string")).items()):
        for stage,filter_ in (("all_pairs",lambda z:True),("neighbors",lambda z:z["adjacent"]),
                              ("accepted",lambda z:z["adjacent"] and z["admitted"]),
                              ("both",lambda z:z["adjacent"] and z["admitted"] and z["prev_pass"])):
            g=[q for q in group if filter_(q)]
            if stage!="all_pairs":
                assert len({(t["cohort"],t["pr"]) for t in g})==len(g)
            yield dict(phase=phase,policy=method,budget=k,subset=stage,comparisons=len(g),
                       sources=len({(v["cohort"],v["prev"]) for v in g}),
                       n_harm=sum(t["harm"]>0 for t in g),inputs=sum(t["harm"] for t in g),
                       past=sum(t["prev_harm"] for t in g),shared=sum(t["same"] for t in g),
                       strict_shared=sum(t["strict_same"] for t in g),
                       slow_fast=sum(t["slow_fast"] for t in g),fast_slow=sum(t["fast_slow"] for t in g),
                       **{f:sum(float(t[f]) for t in g) for f in metrics})


def matched(dest):
    joint=read(dest/"joint_shared.csv")
    soft=[t for t in read(dest/"soft_cells.csv") if (t["before"],t["after"])==("old","new")]
    for ph in ("evict","repeat"):
        data=[q for q in soft if q["phase"]==ph]
        lookup={(q["pr"],q["index"]):q for q in data}
        assert len(data)==len(lookup)==260
        pairs=[]
        for i in range(130):
            a,b=(lookup[p,str(i)] for p in ("122970","144679"))
            assert a["valid"]==b["valid"]=="1"
            assert all(a[k]==b[k] for k in ("m","n","dtype","xoff"))
            pairs.append((a,b))
        yield dict(phase=ph,op="softmax",**overlap(pairs))
        def side(t,tag):
            return {k:t[tag+"_"+k] for k in ("harmed","gain","robust")}
        controls=[t for t in joint if t["phase"]==ph and t["stage"]=="edge"]
        assert len(controls)==96 and all(t["valid"]=="1" for t in controls)
        yield dict(phase=ph,op="groupnorm",**overlap([(side(t,"pt"),side(t,"lg")) for t in controls]))


def materialize(frames,dest=ROOT):
    comparisons,cells,ranked=[],[],[]
    for frame in frames:
        cases(frame,dest,comparisons,cells,ranked)
    overview=list(summarize([dict(**x,budget_string=str(x["budget"])) for x in ranked]))
    return dict(pairs=comparisons,cases=cells,ranks=ranked,summary=overview,controls=list(matched(dest)))


def main(dest=ROOT):
    t=materialize(COHORTS,dest)
    counts=t["pairs"]
    assert len(counts)==2*sum(len(list(population(tag))) for tag in COHORTS)
    assert sum(r["matched"]==16 and r["adjacent"] for r in counts)==22
    for k,rows in t.items():
        write_csv(dest/f"recurrence_{k}.csv",rows)
    print("History",len(counts)//2,"pairs",sum(v["eligible"] and v["adjacent"]
          and v["phase"]=="graph" for v in counts),"comparable neighbors")


if __name__=="__main__":
    main()
