"""Reconstruct the sequence of the two extra tests after each public panel."""
from collections import Counter
from hashlib import sha256
from math import fsum, isclose
from statistics import median

from .author_order_design import FRAME, RULES, ROUNDS, task, verify
from .author_orders import ROOT, validate, location
from .graph_report import ROOT as TABLES, by
from .neighbors_budget import outcome, ensure
from .neighbors_design import encode, read
from .neighbors_report import ticks, pair, panel_score
from .stats import data, write_csv

# The methods cross the source of alerts with the source of the charge, including the suite cost.
CONFIGS={"replay":(0,0),"costs":(0,1),"alarms":(1,0),"actual":(1,1)}
BUDGETS={"count":(1,2),"seconds":(.25,1.),"fraction":(.25,1.)}
FIELDS=("alarm","hit","located","unsupported","unconfirmed","miss","tests","seconds","over",
        "over_seconds","suite_seconds","admitted","admitted_harm","admitted_hit","admitted_located",
        "invalid","late","within_suite","expense_ratio","over_suite","changed_location","changed_alarm",
        "new_location","lost_location","different_trigger","missed_location")
MODES=("direct","graph")


def process(folder,p,r,rule,header):
    plan=task(p,r,rule)
    log=validate(location(folder,p,r,rule),p,r,rule)
    info=log[1]
    assert info["builds"]==header[1]["builds"]
    for k in ("packages","driver","nvcc","python","cuda","gpu"):
        assert log[0][k]==header[0][k]
    for k,h in header[0]["digest"].items():
        assert log[0]["digest"][k]==h,(p,k,h)
    primary=info["phase"]
    groups=by(log[2:-2],("pos","index"))
    assert len(groups)==len(plan)
    for pos,q in enumerate(plan):
        i=q["index"]
        rows=groups[pos,i]
        additional=pos>=len(plan)-2
        assert rows[0]["kind"]=="open_input" and rows[-1]["kind"]=="close_input"
        assert all((v["pr"],v["rule"],v["run"],v["extra"])==(p,rule,r,additional) for v in rows)
        checks=[x for x in rows if x["kind"] in ("check","reference","finish","invalid")]
        valid=rows[-1]["ok"]
        assert checks and valid==all(x.get("valid",False) for x in checks)
        times=[x for x in rows if x["kind"]=="time"]
        names=set(("aa","new","old"))
        if q.get("control"):
            names.add(q["control"])
        rec=dict(pr=p,run=r,rule=rule,index=i,pos=pos,extra=int(additional),phase=primary,
                 cost=rows[-1]["cost"],valid=int(valid),alarm=0,signature="")
        if valid:
            assert sum(x["kind"]=="check" for x in checks)==4
            assert sorted(x["phase"] for x in times)==sorted(MODES)
            for t in times:
                assert t["inner"]==1 and t["prep"]=="evict" and len(t["order"])==31
                assert all(sorted(a)==sorted(names) for a in t["order"])
                assert set(t["samples"])==names and t["wall_s"]>0
            record,=[t for t in times if t["phase"]==primary]
            signature=encode([(t["phase"],t["order"]) for t in times])
            rec.update(signature=sha256(signature.encode()).hexdigest())
            samples={k:ticks(values) for k,values in record["samples"].items()}
            for ref in ("old","aa"):
                stats=pair(samples[ref],samples["new"])
                rec.update({ref+"_"+k:stats[k] for k in ("num","den","ratio","delta")})
            dup=pair(samples["old"],samples["aa"])
            rec.update(aa_check=dup["ratio"],aa_delta_us=dup["delta"],
                       alarm=int(5*rec["old_num"]>6*rec["old_den"]))
        yield rec


def columns(original):
    return {int(t["index"]):dict(index=int(t["index"]),cost=float(t["cost"]),
              loss=int(t["loss"]),alarm=int(t["alarm"]),valid=int(t["screen_ok"]))
            for t in original}


def replay(ids,observed,earlier,harm,admitted,kind,limit,method):
    """Cross the alert and cost sources, applying decisions only to the observed prefix."""
    use_alarm,use_cost=CONFIGS[method]
    source=observed if use_alarm else earlier
    cost=observed if use_cost else earlier
    eligible=admitted[use_alarm]
    public=fsum(cost[i]["cost"] for i in ids[:-2])
    assert public>0 and len(set(ids))==len(ids)
    cap=limit if kind=="seconds" else public*limit if kind=="fraction" else float("inf")
    n=int(limit) if kind=="count" else 2
    elapsed=0.
    alarm=loc=tests=late=invalid=0
    first=""
    for i in ids[-2:][:n]:
        if elapsed>=cap:
            break
        elapsed+=cost[i]["cost"]
        tests+=1
        t=source[i]
        invalid+=int(not t["valid"])
        assert not t["alarm"] or t["valid"]
        if t["alarm"]:
            if elapsed<=cap:
                alarm=1
                loc=earlier[i]["loss"]
                first=i
            else:
                late=1
            break
    d=outcome(harm,alarm,loc,tests,elapsed,max(elapsed-cap,0.))
    ensure(d,harm,n)
    return dict(**d,first=first,suite_seconds=public,admitted=eligible,admitted_harm=eligible*harm,
                admitted_hit=eligible*d["hit"],admitted_located=eligible*loc,invalid=invalid,late=late,
                expense_ratio=elapsed/public,within_suite=int(elapsed<=public),over_suite=int(elapsed>public),
                missed_location=harm-loc)


def decisions(before,actual,allowed,group):
    ids=[x["index"] for x in actual]
    public=actual[:-2]
    assert [x["extra"] for x in actual]==[0]*len(public)+[1,1]
    assert sorted(ids[:-2])==list(range(len(public)))
    harmful=int(any(x["loss"] for i,x in before.items() if i>=len(public)))
    observed={x["index"]:x for x in actual}
    assert len(observed)==len(ids)
    score=panel_score(public)
    gates=(allowed,score.get("old_pass",0))
    row=actual[0]
    record=dict(sample=group,pr=row["pr"],round=row["run"],policy=row["rule"],tests1=ids[-2],tests2=ids[-1],
                suite=len(public),harm=harmful,valid=int(all(t["valid"] for t in public)),
                replay_gate=allowed,actual_gate=gates[1],**score)
    for kind,limits in BUDGETS.items():
        for limit in limits:
            base=replay(ids,observed,before,harmful,gates,kind,limit,"replay")
            for name in CONFIGS:
                z=replay(ids,observed,before,harmful,gates,kind,limit,name)
                yield dict(**record,kind=kind,limit=limit,method=name,**z,
                           changed_location=int(z["located"]!=base["located"]),
                           changed_alarm=int(z["alarm"]!=base["alarm"]),
                           new_location=int(z["located"]>base["located"]),
                           lost_location=int(z["located"]<base["located"]),
                           different_trigger=int(z["first"]!=base["first"]))


def matched(inputs):
    """One row per real job. Prefix matches use the order, cost and alert separately."""
    for (p,r),runs in by(inputs,("pr","run")).items():
        for a in by(runs,("index",)).values():
            assert len({q["signature"] for q in a if q["valid"]})<=1
        group=by(runs,("rule",))
        assert len(group)==len(RULES)
        public={tuple(x["index"] for x in run[:-2]) for run in group.values()}
        assert len(public)==1
        for (rule,),v in group.items():
            sec=fsum(x["cost"] for x in v[:-2])
            extras=v[-2:]
            total=fsum(x["cost"] for x in extras)
            j,k=[x["index"] for x in extras]
            alike=[t for t in group.values() if t[-2]["index"]==j and t[-1]["index"]==k]
            outcomes={tuple((x["valid"],x["alarm"]) for x in t[-2:]) for t in alike}
            gates={panel_score(t[:-2]).get("old_pass",0) for t in group.values()}
            yield dict(sample="framework" if FRAME[p]=="FW" else "later",pr=p,round=r,policy=rule,
                       public=len(v)-2,first=j,second=k,seconds=sec,extra=total,fraction=total/sec,
                       first_s=extras[0]["cost"],second_s=extras[1]["cost"],
                       first_valid=extras[0]["valid"],second_valid=extras[1]["valid"],
                       first_alarm=extras[0]["alarm"],second_alarm=extras[1]["alarm"],
                       same=len(alike),conflict=int(len(outcomes)>1),gate_changes=int(len(gates)>1),
                       valid=int(all(x["valid"] for x in v)),**panel_score(v[:-2]))


def summarize(records):
    names=("sample","policy","kind","limit","method")
    for args,sub in by(records,names).items():
        grouped=by(sub,("pr",))
        assert len(grouped)==(9 if args[0]=="later" else 8)
        assert all(sorted(x["round"] for x in v)==list(ROUNDS) for v in grouped.values())
        n=len(grouped)
        out=dict(zip(names,args,strict=True))
        out.update(changes=n,attempts=len(sub),harm=sum(q[0]["harm"] for q in grouped.values()))
        for field in FIELDS:
            out[field]=fsum(fsum(x[field] for x in v)/len(v) for v in grouped.values())
        assert isclose(out["hit"]+out["miss"],out["harm"])
        assert isclose(out["new_location"]+out["lost_location"],out["changed_location"])
        assert isclose(out["admitted_hit"],out["admitted_located"]+
                       fsum(t["admitted"]*t["unconfirmed"] for t in sub)/3)
        counts=Counter(sum(x["located"] for x in v) for v in grouped.values() if v[0]["harm"])
        out.update({f"rounds{r}":counts[r] for r in range(4)})
        out.update(median_seconds=median(x["seconds"] for x in sub),
                   median_suite=median(x["suite_seconds"] for x in sub),
                   median_ratio=median(x["expense_ratio"] for x in sub),
                   total_ratio=out["seconds"]/out["suite_seconds"],
                   max_ratio=max(x["expense_ratio"] for x in sub))
        for r in ROUNDS:
            out[f"located{r}"]=sum(t["located"] for t in sub if t["round"]==r)
        yield out


def main(folder=ROOT,dest=TABLES):
    plan=verify()
    head={p:data(folder.parent/"neighbors"/f"{p}-0.jsonl.gz")[:2] for p in FRAME}
    before=by([t for t in read(dest/"neighbors_inputs.csv") if t["primary"]=="1"],("pr",))
    panels={int(t["pr"]):t for t in read(dest/"neighbors_panels.csv") if t["primary"]=="1"}
    details=[]
    inputs=[]
    for job in plan:
        p,r,rule=job["pr"],job["round"],job["rule"]
        old=columns(before[str(p),])
        prior=panels[p]
        allowed=int(prior.get("old_pass0") or "0")
        cases=list(process(folder,p,r,rule,head[p]))
        assert int(prior["public"])==len(cases)-2
        inputs.extend(cases)
        details.extend(decisions(old,cases,allowed,prior["sample"]))
    assert len(inputs)==4920 and len(details)==408*24
    match=list(matched(inputs))
    summary=list(summarize(details))
    assert len(summary)==2*8*24 and len(match)==408
    for t in summary:
        if t["kind"]=="count":
            other,=[b for b in summary if all(t[k]==b[k] for k in ("kind","sample","policy","limit"))
                    and b["method"]==("actual" if CONFIGS[t["method"]][0] else "replay")]
            for k in ("alarm","hit","located","tests"):
                assert t[k]==other[k]
    for name,records in (("inputs",inputs),("jobs",match),("decisions",details),("summary",summary)):
        write_csv(dest/f"author_{name}.csv",records)
        print(name,len(records))
    for t in summary:
        if t["kind"]=="count" and t["limit"]==2 and t["method"]=="actual":
            print(t["sample"],t["policy"],round(t["located"],3),"/",t["harm"])


if __name__=="__main__":
    main()
