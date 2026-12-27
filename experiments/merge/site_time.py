"""An exact finite-pool comparison at the same time and count caps."""
from collections import defaultdict
from itertools import combinations
from math import comb, isclose

from .design import read
from .graph_report import ROOT, by
from .site_report import macro, priorities, SETTING
from .stats import write_csv

NS=10**9
CAPS=(2,5)
SECONDS=(.25,.5,1,2,5,None)
METRICS=("error_pp","error_us","located","zero","overrun","late_s","completed","spent_s",
         "used_s","direction","direction_both","alarm","absent")


def spend(costs,cap,deadline,order=None):
    """Yield (completed set, probability, conditional mean late cost). Costs in ns."""
    n=len(costs)
    assert n and cap>0 and all(c>0 for c in costs)
    cap=min(n,cap)
    if deadline is None:
        deadline=sum(costs)
    assert deadline>=0
    if order is not None:
        assert sorted(order)==list(range(n))
        elapsed=0
        for j,i in enumerate(order[:cap]):
            if elapsed==deadline or elapsed+costs[i]>deadline:
                yield tuple(order[:j]),1.,0 if elapsed==deadline else costs[i]
                return
            elapsed+=costs[i]
        yield tuple(order[:cap]),1.,0
        return
    indexes=range(n)
    for s in range(cap+1):
        p=1./comb(n,s)
        for group in combinations(indexes,s):
            slack=deadline-sum(costs[i] for i in group)
            if slack<0:
                continue
            if slack==0 or s==cap:
                yield group,p,0
                continue
            # Each possible next item that times out terminates with this prefix set.
            late=[c for i,c in enumerate(costs) if c>slack and i not in group]
            if late:
                yield group,p*len(late)/(n-s),sum(late)/len(late)


def assess(costs,delta,alarm,truth,actual,base,direction,both,cap,deadline,order=None):
    values=defaultdict(float)
    total=0.
    for group,p,late in spend(costs,cap,deadline,order):
        total+=p
        usable=sum(costs[i] for i in group)
        projection=sum(delta[k] for k in group)
        gap=abs(actual-projection)
        quantities=dict(error_us=gap,error_pp=100*gap/base,
                        located=any(alarm[i] and truth[i] for i in group),
                        alarm=any(alarm[i] for i in group),
                        zero=not group, absent=(projection==0),
                        overrun=late>0,late_s=late/NS,completed=len(group),
                        spent_s=(usable+late)/NS,used_s=usable/NS,
                        direction=direction*projection>0,direction_both=both*projection>0)
        for k,v in quantities.items():
            values[k]+=p*v
    assert isclose(total,1,abs_tol=1e-10) and set(values)==set(METRICS)
    if not any(truth):
        values["located"]=None
    if not direction:
        values["direction"]=None
    if not both:
        values["direction_both"]=None
    return dict(values)


def case(setting,grid,inputs,old,baseline):
    observations=sorted(inputs,key=lambda z:int(z["index"]))
    nodes=[dict(index=int(q["index"]),size=int(q["elements"]),width=int(q["width"]),
                count=int(q["count"])) for q in observations]
    ranks=priorities(nodes)
    ranks["uniform"]=None
    assert len(nodes)>1
    assert all(r["eligible"]=="1" for r in old)
    ops={x["index"]:x for x in grid if x["phase"]=="op" and x["arm"]=="new" and x["prep"]==setting["prep"]}
    full,=[x for x in grid if x["phase"]=="full" and x["arm"]=="all"]
    assert full["ratio"]==baseline["ratio"] and baseline["valid_all"]=="1" and baseline["stable_aa"]=="1"
    both={"faster":-1,"slower":1,"inside":0,"unresolved":0}[baseline["both_material"]]
    assert len(ops)==len(nodes)
    n_obs=[ops[x["index"]] for x in observations]
    actual=float(full["delta"])
    base=float(full["old_us"])
    direction=int(full["material"])
    terms=[float(r["delta0"])*q["count"] for r,q in zip(n_obs,nodes,strict=True)]
    alarm=[int(x["alarm"]) for x in n_obs]
    truth=[int(x["harm20"]) for x in n_obs]
    old={(int(x["budget"]),x["strategy"]):x for x in old}
    for measure in ("timing","with_capture"):
        costs=[round(NS*(float(x["wall_s0"])+(float(x["setup_s0"]) if measure=="with_capture" else 0)))
               for x in n_obs]
        for cap in CAPS:
            for seconds in SECONDS:
                deadline=None if seconds is None else int(seconds*NS)
                for policy,order in ranks.items():
                    scores=assess(costs,terms,alarm,truth,actual,base,direction,both,cap,deadline,order)
                    if deadline is None:
                        ref=old[cap,policy]
                        for new,k in (("located","located"),("error_pp","error_pp"),("alarm","alarm"),
                                      ("direction","sign_correct"),("completed","tested")):
                            if scores[new] is None:
                                assert not ref[k]
                            else:
                                assert isclose(scores[new],float(ref[k]),abs_tol=1e-8),(new,scores[new],ref[k])
                        expected=float(ref["calibrate_s"])+(float(ref["capture_s"]) if measure=="with_capture" else 0)
                        assert isclose(scores["spent_s"],expected,abs_tol=1e-8)
                    yield dict(**setting,charge=measure,cap=cap,budget=seconds or "none",strategy=policy,
                               signatures=len(nodes),local_harm=int(any(truth)),material=direction,
                               label_both=baseline["both_material"],**scores)


def aggregate(items):
    labels=("prep","charge","cap","budget","strategy")
    for key,group in by(items,labels).items():
        assert len(group)==19
        for pr in (None,*sorted(set(x["pr"] for x in group))):
            cases=[x for x in group if not pr or x["pr"]==pr]
            out=dict(zip(labels,key),pr=pr,n=len(cases))
            for k in METRICS:
                out[k],n,m=macro(cases,k)
                if k in ("direction","direction_both","located"):
                    out[k+"_n"],out[k+"_prs"]=n,m
            yield out


def main(root=ROOT):
    summary=by(read(root/"sites_summary.csv"),SETTING)
    signatures=by(read(root/"site_signatures.csv"),(*SETTING,"prep"))
    old=by(read(root/"site_policy_settings.csv"),(*SETTING,"prep"))
    baseline=by([x for x in read(root/"model_baselines.csv") if x["study"]=="sites" and x["arm"]=="all"],SETTING)
    assert sum(map(len,signatures.values()))==350 and len(summary)==len(baseline)==19
    table=[]
    for key,items in signatures.items():
        b,=baseline[key[:-1]]
        table.extend(case(dict(zip((*SETTING,"prep"),key)),summary[key[:-1]],items,old[key],b))
    assert len(table)==19*2*2*2*len(SECONDS)*8
    write_csv(root/"site_time_settings.csv",table)
    write_csv(root/"site_time.csv",list(aggregate(table)))


if __name__=="__main__":
    main()
