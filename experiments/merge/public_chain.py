"""Joint ledger from matched examples to changes with measured model losses."""
from collections import Counter
from math import fsum,isclose

from .author_order_design import ROUNDS,RULES
from .design import read
from .graph_report import ROOT,by
from .stats import write_csv

OUTCOMES=("none_on_grid","not_selected","silent","other_alarm","located")
PANELS=("later","framework")


def state(t):
    if int(t["selected"])==0:
        assert not t["settings"] and not t["loss"]
        return "unmeasured"
    if int(t["loss"]):
        return "loss"
    return ("within_or_gain" if int(t["gain"])+int(t["bounded"])==int(t["settings"])
            else "incomplete")


def condition(order,inputs,alarm):
    """Classify failures of *location*, preserving the actual first alert elsewhere."""
    assert len(order)==2 and order[0]!=order[1] and set(order)<=set(inputs)
    assert alarm is None or alarm in order
    if not any(int(t["loss"]) for t in inputs.values()):
        return OUTCOMES[0]
    if not any(int(inputs[q]["loss"]) for q in order):
        return OUTCOMES[1]
    if alarm is None:
        return OUTCOMES[2]
    if not int(inputs[alarm]["loss"]):
        return OUTCOMES[3]
    return OUTCOMES[4]


def trials(links,details,measure,cases,panels):
    for v in details:
        if (v["method"],v["kind"],float(v["limit"]))!=("actual","count",2):
            continue
        p,r,rule=v["pr"],v["round"],v["policy"]
        t=links[p]
        job=measure[p,r,rule]
        assert t["sample"]==job["sample"]==v["sample"]
        assert job["public"]==v["suite"]==t["public"]==panels[p]["public"]
        ids=[job["first"],job["second"]]
        assert ids==[v["tests1"],v["tests2"]]
        alarm=next((i for i,name in zip(ids,("first_alarm","second_alarm"),strict=True)
                    if int(job[name])),None)
        assert int(v["alarm"])==int(alarm is not None)
        assert v["first"]==(alarm or "")
        stage=condition(ids,cases[p],alarm)
        assert int(v["located"])==int(stage=="located")
        assert int(v["harm"])==int(stage!="none_on_grid")==int(int(panels[p]["loss"])>0)
        assert len(cases[p])==int(panels[p]["additional"])
        assert int(v["tests"])==1+int(alarm!=ids[0])
        price=float(job["first_s"])+(0 if alarm==ids[0] else float(job["second_s"]))
        assert isclose(price,float(v["seconds"]))
        yield dict(sample=v["sample"],pr=p,policy=rule,round=r,model=state(t),selected=int(t["selected"]),
                   first=ids[0],second=ids[1],gate=int(v["actual_gate"]),alarm=int(v["alarm"]),
                   trigger=alarm or "",located=int(v["located"]),status=stage,tests=int(v["tests"]),
                   new_location=int(stage=="located" and cases[p][alarm]["overlap"]=="new"),
                   joint=int(stage=="located" and int(cases[p][alarm]["joint_loss"])),
                   suite_s=float(job["seconds"]),both_s=float(job["extra"]),stop_s=price)


def summary(raw,reference):
    for (sample,rule),included in by(raw,("sample","policy")).items():
        for view in ("all","consumer","loss"):
            sub=[x for x in included if view=="all" or (view=="consumer" and x["selected"]) or
                 (view=="loss" and x["model"]=="loss")]
            groups=by(sub,("pr",))
            assert all(sorted(int(y["round"]) for y in z)==list(ROUNDS) for z in groups.values())
            def total(k):
                return fsum(x[k] for x in sub)/len(ROUNDS)
            counts=Counter(x["status"] for x in sub)
            out=dict(sample=sample,policy=rule,scope=view,n=len(groups),jobs=len(sub))
            for k in OUTCOMES:
                out[k]=counts[k]/len(ROUNDS)
            assert isclose(fsum(out[k] for k in OUTCOMES),len(groups))
            assert isclose(total("located"),out["located"])
            for key in ("gate","alarm","new_location","joint","tests","suite_s","both_s","stop_s"):
                out[key]=total(key)
            out["after_gate"]=fsum(x["located"]*x["gate"] for x in sub)/len(ROUNDS)
            out["replay"]=fsum(float(reference[p,rule]["located"]) for p, in groups)
            out["all_rounds"]=sum(all(t["located"] for t in items) for items in groups.values())
            out["any_round"]=sum(any(t["located"] for t in items) for items in groups.values())
            yield out


def main(dest=ROOT):
    def table(k):
        return read(dest/(k+".csv"))
    links={t["pr"]:t for t in table("published_models")}
    panels={t["pr"]:t for t in table("neighbors_panels") if t["primary"]=="1"}
    assert set(links)==set(panels) and len(links)==17
    refs={(v["pr"],v["policy"]):v for v in table("neighbors_budget_prs")
          if v["kind"]=="count" and float(v["limit"])==2}
    assert set(refs)=={(p,s) for p in links for s in RULES}
    jobs={(x["pr"],x["round"],x["policy"]):x for x in table("author_jobs")}
    inputs=table("neighbors_inputs")
    cases={p:{t["index"]:t for t in inputs if t["pr"]==p and t["primary"]=="1" and
              t["overlap"]!="public"} for p in links}
    raw=list(trials(links,table("author_decisions"),jobs,cases,panels))
    assert len(raw)==408 and {(x["pr"],x["round"],x["policy"]) for x in raw}==set(jobs)
    records=[]
    for p,t in links.items():
        q=panels[p]
        assert t["phase"]==q["phase"] and int(t["loss_pr"])==int(t["selected"])
        pr=dict(**t,model_status=state(t))
        for k in ("replay","repeat","additional","all_loss","all_reversal","unit_loss","unit_reversal"):
            pr["edit_"+k]=int(q[k])
        pr["unseen_loss"]=sum(int(u["loss"]) for u in cases[p].values() if u["overlap"]=="new")
        for k in RULES:
            subset=[x for x in raw if x["policy"]==k and x["pr"]==p]
            assert len(subset)==3
            pr[k+"_alarms"]=sum(x["alarm"] for x in subset)
            pr[k+"_locations"]=sum(x["located"] for x in subset)
        records.append(pr)
    final=list(summary(raw,refs))
    assert len(final)==48
    for name,data in (("ledger",records),("jobs",raw),("policies",final)):
        write_csv(dest/f"public_chain_{name}.csv",data)


if __name__=="__main__":
    main()
