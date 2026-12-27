"""Read the realized operator trials and model settings directly, then verify the linked counts."""
from collections import defaultdict
import csv
from fractions import Fraction as F
from itertools import product
from math import isclose, prod
from pathlib import Path

BASE=Path(__file__).resolve().parent
DATA=BASE/"results"/"tables"
STATES=("none_on_grid","not_selected","silent","other_alarm","located")
SCOPES={"full":None,"one":1,"four":4}
COSTS=("suite_s","both_s","stop_s")
OBS=("alarm","gate","tests","after_gate","joint")+STATES+COSTS
COUNTS=("alarm","after_gate","joint","held","edited","either")+STATES
ALL=("alarm","located","gate","tests")+COSTS


def read(name,root=DATA):
    with (root/(name+".csv")).open(encoding="utf8",newline="") as f:
        return list(csv.DictReader(f))


def indexed(name,keys):
    lines=read(name)
    out={tuple(row[k] for k in keys):row for row in lines}
    assert len(out)==len(lines)
    return out


def check(row,expected):
    assert set(expected)==set(row),(sorted(set(row)-set(expected)),sorted(set(expected)-set(row)))
    for k,v in expected.items():
        if isinstance(v,str):
            assert v==row[k],(k,v,row[k])
        else:
            assert isclose(float(row[k]),float(v),rel_tol=1e-12,abs_tol=1e-13),(k,v,row[k])


def seen(n,loss,k):
    # Draw one setting at a time, conditioning on no earlier loss.
    if k is None:
        return int(bool(loss))
    assert 1<=k<=n and n>=loss>=0
    p=F(1)
    for r in range(k):
        if not p:
            break
        p*=F(n-loss-r,n-r)
    return 1-p


def value(t):
    if t["valid"]=="1":
        v=F(int(t["old_num"]),int(t["old_den"]))
        assert v>0 and int(t["alarm"])==int(v>F(6,5))
        return v
    assert t["alarm"]=="0" and not t["old_num"] and not t["old_den"]
    return None


def trial(plan,seq,loss,joint):
    seq.sort(key=lambda t:int(t["pos"]))
    public,extra=seq[:-2],seq[-2:]
    assert [x["index"] for x in public]==plan["suite"].split()
    order=[x["index"] for x in extra]
    assert order==[plan["first"],plan["second"]]
    assert [t["extra"] for t in seq]==["0"]*len(public)+["1","1"]
    y=[value(x) for x in public]
    gate=int(None not in y and max(y)<=F(6,5) and prod(y)<=F(10,11)**len(y))
    flags=[value(v) for v in extra]
    billed=[]
    alert="-"
    for t,q in zip(extra,flags,strict=True):
        billed.append(float(t["cost"]))
        if q is not None and q>F(6,5):
            alert=t["index"]
            break
    state=("located" if alert in loss else
           "none_on_grid" if not loss else
           "not_selected" if set(order).isdisjoint(loss) else
           "other_alarm" if alert!="-" else "silent")
    rec={s:int(state==s) for s in STATES}
    rec.update(trigger=alert,tests=len(billed),alarm=int(alert!="-"),gate=gate,
               after_gate=gate*int(alert in loss),joint=int(alert in joint),
               suite_s=sum(float(x["cost"]) for x in public),stop_s=sum(billed),
               both_s=sum(float(x["cost"]) for x in extra))
    return rec


def main():
    cases=defaultdict(list)
    models=defaultdict(list)
    edits=defaultdict(list)
    policies=set()
    for v in read("author_inputs"):
        cases[v["pr"],v["rule"],v["run"]].append(v)
        policies.add(v["rule"])
    for v in read("consumer_settings"):
        models[v["pr"]].append(v["status"])
    for v in read("neighbors_inputs"):
        if v["primary"]=="1" and v["overlap"]!="public":
            edits[v["pr"]].append(v)
    assert len(models)==len(edits)==17 and set(models)==set(edits)
    assert len(policies)==8 and len(cases)==408
    assert sum(map(len,models.values()))==624 and sum(map(len,edits.values()))==2284
    original=indexed("published_models",["pr"])
    tests=indexed("consumer_warnings_prs",["pr","policy"])
    totals=indexed("consumer_warnings_policies",["sample","group","exposure","policy"])
    assert len(tests)==136 and len(totals)==144
    observed={}
    for t in read("author_order_plan",BASE):
        p=t["pr"]
        key=p,t["rule"],t["round"]
        loss={x["index"] for x in edits[p] if x["loss"]=="1"}
        joint={x["index"] for x in edits[p] if x["joint_loss"]=="1"}
        assert joint<=loss
        observed[key]=trial(t,cases.pop(key),loss,joint)
    assert not cases and len(observed)==408
    linked=[]
    for p,policy in product(models,policies):
        u=original[p,]
        first=int(int(u["loss_inputs"])>0)
        group="original" if first else ("rms" if p=="77098" else "additional")
        n=len(models[p])
        losses=models[p].count("loss")
        failures=[t for t in edits[p] if t["loss"]=="1"]
        any_local=int(bool(failures))
        assert any_local==int(any(t["overlap"]=="new" for t in failures))
        trials=[observed.pop((p,policy,str(j))) for j in range(3)]
        t=dict(pr=p,url=u["url"],sample=u["sample"],study=group,policy=policy,settings=n,
               model_loss=losses,fresh=sum(x["overlap"]=="new" for x in edits[p]),tested=len(edits[p]),
               observed=len(failures),held=first,edited=any_local,either=max(first,any_local),
               firsts=" ".join(v["trigger"] for v in trials))
        t.update({label:seen(n,losses,k) for label,k in SCOPES.items()})
        t.update({k:sum(v[k] for v in trials)/3 for k in OBS})
        check(tests.pop((p,policy)),t)
        linked.append(t)
    assert not tests and not observed
    for key,line in totals.items():
        sample,group,scope,policy=key
        assert group in ("original","complement","all") and scope in SCOPES
        sub=[u for u in linked if (u["sample"],u["policy"])==(sample,policy) and
             (group=="all" or (group=="original")==bool(u["held"]))]
        assert sub
        z=dict(sample=sample,group=group,exposure=scope,policy=policy,changes=len(sub))
        z["positive"]=sum(u[scope] for u in sub)
        z.update({"all_"+k:sum(u[k] for u in sub) for k in ALL})
        z.update({k:sum(u[k]*u[scope] for u in sub) for k in COUNTS})
        check(line,z)
    print("Matched 408 first alarms or silent trials, 136 policy assignments and 144 exposure summaries.")


if __name__=="__main__":
    main()
