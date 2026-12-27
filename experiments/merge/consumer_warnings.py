"""Consumer-conditioned operator alarms for all public admissions."""
from collections import Counter
from fractions import Fraction as F
from math import fsum,isclose

from .consumer_coverage import draw
from .graph_report import ROOT,by
from .public_chain import OUTCOMES,RULES,PANELS
from .published_models import CATEGORIES
from .stats import write_csv
from .design import read

EXPOSURE=("full","one","four")
GROUPS=("original","complement","all")


def row(t,policy,jobs):
    assert len(jobs)==3 and {v["round"] for v in jobs}=={"0","1","2"}
    p=t["pr"]
    exact=[x for x in jobs if x["status"]=="located"]
    q=dict(pr=p,url=t["url"],sample=t["sample"],study=t["study"],policy=policy,settings=int(t["settings"]),
           model_loss=int(t["loss"]),fresh=int(t["edited_inputs"]),tested=t["tested"],observed=t["observed"],
           held=int(int(t["held_loss"])>0),edited=int(int(t["edited_loss"])>0))
    q["either"]=int(bool(q["held"] or q["edited"]))
    counts=Counter(x["status"] for x in jobs)
    assert set(counts)<=set(OUTCOMES)
    # Check the equivalence of loss indicators on the two edited grids.
    assert counts["none_on_grid"]==(0 if q["edited"] else 3)
    assert all(int(v["located"])==(v["status"]=="located") for v in jobs)
    for k in OUTCOMES:
        q[k]=F(counts[k],3)
    for k in ("alarm","gate","tests","joint"):
        q[k]=F(sum(int(v[k]) for v in jobs),3)
    q["after_gate"]=F(sum(int(v["gate"]) for v in exact),3)
    for k in ("suite_s","both_s","stop_s"):
        q[k]=fsum(float(v[k]) for v in jobs)/3
    q["firsts"]=" ".join(v["trigger"] or "-" for v in sorted(jobs,key=lambda u:u["round"]))
    assert 0<=q["joint"]<=q["located"]<=q["alarm"]<=1
    assert 0<q["stop_s"]<=q["both_s"] and q["tests"]>=1
    z={k:int(t[k]) for k in CATEGORIES}
    assert sum(z.values())==q["settings"] and z["loss"]==q["model_loss"]
    q.update(full=int(q["model_loss"]>0),one=draw(z,1)["any_loss"],four=draw(z,4)["any_loss"])
    assert 0<=q["one"]<=q["four"]<=q["full"]
    return q


def summary(items,group,scope):
    assert items and len({v["pr"] for v in items})==len(items)
    start=items[0]
    assert group in GROUPS and scope in EXPOSURE
    assert all((x["sample"],x["policy"])==(start["sample"],start["policy"]) for x in items)
    n=sum(v[scope] for v in items)
    out=dict(sample=start["sample"],group=group,exposure=scope,policy=start["policy"],changes=len(items),positive=n)
    for k in ("suite_s","both_s","stop_s","alarm","located","gate","tests"):
        out["all_"+k]=sum(t[k] for t in items)
    for key in (*OUTCOMES,"alarm","after_gate","joint","held","edited","either"):
        out[key]=sum(t[scope]*t[key] for t in items)
    assert sum(out[k] for k in OUTCOMES)==n and n-out["none_on_grid"]==out["edited"]
    assert 0<=out["after_gate"]<=out["located"]<=out["edited"]<=out["either"]<=n
    return out


def tables(dest=ROOT):
    ledger={t["pr"]:t for t in read(dest/"consumer_changes.csv")}
    cases=by([t for t in read(dest/"neighbors_inputs.csv") if t["primary"]=="1" and t["overlap"]!="public"],("pr",))
    assert sum(map(len,cases.values()))==2284
    for p,t in ledger.items():
        v=cases[p,]
        fresh=[x for x in v if x["overlap"]=="new"]
        assert len(fresh)==int(t["edited_inputs"]) and sum(int(x["loss"]) for x in fresh)==int(t["edited_loss"])
        t["tested"],t["observed"]=len(v),sum(int(x["loss"]) for x in v)
        assert bool(t["observed"])==bool(int(t["edited_loss"]))
    raw=read(dest/"public_chain_jobs.csv")
    groups=by(raw,("pr","policy"))
    assert len(ledger)==17 and set(groups)=={(p,k) for p in ledger for k in RULES}
    records=[row(t,k,groups[p,k]) for p,t in ledger.items() for k in RULES]
    totals=[]
    for panel in PANELS:
        for group in GROUPS:
            for k in RULES:
                items=[v for v in records if v["sample"]==panel and v["policy"]==k and
                       (group=="all" or ("original" if v["study"]=="original" else "complement")==group)]
                for scope in EXPOSURE:
                    totals.append(summary(items,group,scope))
    assert len(totals)==144
    prev={(u["sample"],u["policy"]):u for u in read(dest/"public_chain_policies.csv") if u["scope"]=="loss"}
    for u in totals:
        if u["group"]=="original" and u["exposure"]=="full":
            v=prev[u["sample"],u["policy"]]
            assert int(v["n"])==u["positive"]
            assert all(isclose(float(v[k]),u[k]) for k in (*OUTCOMES,"after_gate","joint","alarm"))
    return dict(prs=records,policies=totals)


def main(dest=ROOT):
    for name,group in tables(dest).items():
        rows=[{k:float(v) if isinstance(v,F) else v for k,v in x.items()} for x in group]
        write_csv(dest/("consumer_warnings_"+name+".csv"),rows)
        print(name,len(rows))


if __name__=="__main__":
    main()
