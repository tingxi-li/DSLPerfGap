"""Rebuild the two-framework replication from the pinned grid and raw records."""
import json
from math import comb
from fractions import Fraction
from statistics import geometric_mean,median

import numpy as np

from .build import RESULTS
from .design import rank_grid
from .framework_check import validate_manifest,load,signature
from .framework_design import GROUPS,PHASES,POLICIES,BASE,frame,source_notes,verify
from .graph_report import by,ROOT
from .policies import first_alarms,uniform_count
from .stats import pair,bound,write_csv

FAMILY=900*2*2*2*3
BUDGETS=(1,2,3,5,8,16)
ARMS=("old","aa")
AUX=("ordinary","distribution","duplicate")


def compact(d):
    return json.dumps(d,sort_keys=True,separators=(",",":"))


def compare(x,y,family=FAMILY):
    a,b=np.array(x),np.array(y)
    return dict(**pair(a,b),strict_lo=bound(b/a,family),strict_hi=-bound(-b/a,family),
                strict_delta=bound(b-a,family))


def selection_median(base,changed,ordinary):
    # The 1.10x criterion includes equality. If a single floating division
    # can change that decision, compare the logged decimals as fractions.
    if abs(ordinary-10/11)>1e-12:
        return ordinary
    paired=[Fraction(str(b))/Fraction(str(a)) for a,b in zip(base,changed,strict=True)]
    return float(median(paired))


def records(root,checks,nodes):
    manifest=validate_manifest(root)
    for group in GROUPS:
        for run in range(3):
            for c,q in load(root,group,run,manifest):
                s=q["setup"]
                ident=dict(pr=c["pr"],index=c["index"],op=c["op"],group=group,run=run)
                for z in q["checks"]:
                    for arm in BASE:
                        v=z["quality"][arm]
                        for slot,t in sorted(v["checks"].items()):
                            t=t.copy()
                            alt=t.pop("inverse",{})
                            checks.append(dict(**ident,stage=z["stage"],arm=arm,slot=slot,
                                valid=int(v["valid"]),conventional=int(v["conventional"]),
                                guards=int(z["guards"]),intact=int(z["intact"]),
                                equal=int(z["duplicate_equal"][slot]),**t,**{"inverse_"+k:u for k,u in alt.items()}))
                rec=dict(**ident,**{k:q[k] for k in ("valid","error","seconds",*AUX)},
                         details=compact(q["details"]) if q["details"] else "")
                if s:
                    for a in BASE:
                        ns=s["nodes"][a]
                        rec["trace_"+a]=q["signatures"][a]
                        rec["full_"+a]=signature(ns,True)
                        for n in sorted(ns,key=compact):
                            nodes.append(dict(**ident,arm=a,trace=rec["trace_"+a],**n))
                    rec.update(setup_s=s["elapsed"],prepare_s=s["prepare_s"],capture_s=s["capture_s"],
                               prefix=s["input_prefix"])
                    assert rec["trace_old"]==rec["trace_aa"]
                for phase in PHASES:
                    row=dict(**rec,phase=phase)
                    if s:
                        sample=q["times"][phase]
                        t=sample["samples"]
                        aa=pair(t["old"],t["aa"])
                        row.update(wall_s=sample["wall_s"],cost_s=sample["wall_s"]+s["elapsed"],
                                   aa=aa["ratio"],aa_lo=aa["lo"],aa_hi=aa["hi"],aa_us=aa["delta"],
                                   stable=int(1/1.05<=aa["ratio"]<=1.05 or abs(aa["delta"])<2))
                        for a,prefix in zip(ARMS,("","other_")):
                            estimates=compare(t[a],t["new"])
                            if c["dev"] or c["public"]:
                                estimates["ratio"]=selection_median(t[a],t["new"],estimates["ratio"])
                            row.update({prefix+k:v for k,v in estimates.items()})
                    yield row


def collapse(c,group):
    a,b,d=sorted(group,key=lambda x:x["run"])
    assert [u["run"] for u in (a,b,d)]==[0,1,2]
    assert all(u["pr"]==c["pr"] and u["index"]==c["index"] and u["phase"]==a["phase"] for u in group)
    row=dict(**c,phase=a["phase"],group=a["group"],timed=sum("ratio" in z for z in group),
             error="|".join(sorted({u["error"] for u in group if u["error"]})),
             **{k:min(u[k] for u in group) for k in ("valid",*AUX)})
    for u in group:
        for k in ("ratio","delta","lo","hi","delta_lo","aa","other_ratio"):
            row[k+str(u["run"])]=u.get(k)
        row["prefix"+str(u["run"])]=u.get("prefix")
    if row["valid"]:
        assert row["timed"]==3 and not row["error"]
        limits={"lower":("lo",min),"upper":("hi",max),"delta_lower":("delta_lo",min),
                "strict_lo":("strict_lo",min),"strict_hi":("strict_hi",max),"strict_delta":("strict_delta",min)}
        for p in ("","other_"):
            for key,(src,reduce) in limits.items():
                row[p+key]=reduce(u[p+src] for u in (b,d))
        for k in ("ratio","old_us","new_us","delta","other_ratio"):
            row[k]=median(u[k] for u in group)
        lower=row["lower"]
        both=min(lower,row["other_lower"])
        joint=min(row["strict_lo"],row["other_strict_lo"])
        floor=min(row["strict_delta"],row["other_strict_delta"])
        stable=min(b["stable"],d["stable"])
        row.update(harmed=int(lower>1.20),gain=int(row["upper"]<1/1.10),alarm=int(a["ratio"]>1.20),
                   aa_harm=int(min(b["aa_lo"],d["aa_lo"])>1.20),stable=stable,
                   adjusted=int(row["strict_lo"]>1.20),harm2=int(lower>1.20 and row["delta_lower"]>2),
                   both=int(both>1.20),robust=int(both>1.20 and joint>1.20 and floor>2 and stable),
                   strict_gain=int(max(row["strict_hi"],row["other_strict_hi"])<1/1.10),
                   screened=int(a["ratio"]>1.20 and lower>1.20),
                   same_trace=int(a["trace_new"]==a["trace_old"]),same_launch=int(a["full_new"]==a["full_old"]),
                   invariant=int(all(len({z["trace_"+arm] for z in group})==1 for arm in ARMS+("new",))),
                   setup_s=a["setup_s"],wall_s=a["wall_s"],seconds0=a["cost_s"],
                   old_path=a["trace_old"],new_path=a["trace_new"])
    return row


def labels(ratios):
    speed=1/geometric_mean(ratios)
    return dict(speed=speed,worst=max(ratios),passed=int(speed>=1.10),all_pass=int(max(ratios)<=1/1.10),
                guarded=int(speed>=1.10 and max(ratios)<=1.20),nloss=sum(v>1.20 for v in ratios))


def annotate(cells,meta,what):
    selected=[x for x in cells if x[what]]
    held=[x for x in cells if x["core"] and not x["dev"]]
    assert len(selected) and len(held)==16 and not any(x[what] for x in held)
    assert all(x["pr"]==meta["pr"] for x in cells)
    complete=all(x["valid"] for x in selected+held)
    row=dict(**meta,phase=cells[0]["phase"],gate=what,examples=len(selected),n_held=len(held),
             complete=int(complete),valid_examples=sum(x["valid"] for x in selected),
             valid_held=sum(x["valid"] for x in held),primary=0,repeated=0,every=0,guarded=0,harm=None,
             **{k:int(all(x[k] for x in selected+held)) for k in AUX})
    if row["valid_examples"]==len(selected):
        for r in range(3):
            suff=str(r)
            L=labels([x["ratio"+suff] for x in selected])
            row.update({k+suff:v for k,v in L.items()})
            row["secondary"+suff]=int(labels([x["other_ratio"+suff] for x in selected])["passed"])
        row.update(primary=int(complete and row["passed0"]),
                   repeated=int(complete and all(row["passed"+str(r)] for r in range(3))),
                   persistent=int(complete and all(row[k+str(r)] for r in range(3) for k in ("passed","secondary"))),
                   every=int(complete and row["all_pass0"]),guarded=int(complete and row["guarded0"]),
                   example_losses=sum(x["harmed"] for x in selected),example_gains=sum(x["gain"] for x in selected),
                   example_strict_gains=sum(x["strict_gain"] for x in selected))
    if complete:
        w=max(held,key=lambda x:x["ratio"])
        row.update(worst=w["ratio"],worst_index=w["index"],best=min(x["ratio"] for x in held),
                   harmful_inputs=sum(x["harmed"] for x in held),gains=sum(x["gain"] for x in held),
                   alarms=sum(x["alarm"] for x in held),aa_harms=sum(x["aa_harm"] for x in held),
                   screened_inputs=sum(x["screened"] for x in held),robust_inputs=sum(x["robust"] for x in held),
                   held_speed0=1/geometric_mean(x["ratio0"] for x in held),
                   held_speed=1/geometric_mean(x["ratio"] for x in held))
        for k,src in (("harm","harmed"),("alarm","alarm"),("screened","screened"),("adjusted","adjusted"),
                      ("floor","harm2"),("both","both"),("robust","robust"),("gain","gain")):
            row[k]=int(any(x[src] for x in held))
        row.update(consistent=int(row["persistent"] and row["robust"]),
                   reversal=int(row["harm"] and row["gain"]),
                   avg_miss=int(row["harm"] and row["held_speed0"]>=1.10))
    return row,held

def policy_cases(meta,anchor,held):
    assert anchor["dev"] and meta["primary"]
    cases=sorted(held,key=lambda c:c["index"])
    assert [x["index"] for x in cases]==list(range(1,17))
    observed=[dict(c,stratum=(c["old_path"],c["new_path"])) for c in [anchor,*cases]]
    rank_grid(observed)
    alarm=[v["alarm"] for v in cases]
    truth=[v["harmed"] for v in cases]
    price=[v["seconds0"] for v in cases]
    wall=[v["wall_s"] for v in cases]
    capture=sum(x["setup_s"] for x in cases)
    agree=[bool(a and b) for a,b in zip(alarm,truth)]
    assert bool(meta["harm"])==any(truth)
    for policy in (*POLICIES,"observed","uniform"):
        if policy!="uniform":
            rank=[c["path"] for c in observed[1:]] if policy=="observed" else [v[policy] for v in cases]
            assert sorted(rank)==list(range(1,17))
            order=np.array([np.argsort(rank)])
            indices=order[0].tolist()
        for k in BUDGETS:
            base=dict(pr=meta["pr"],project=meta["project"],phase=meta["phase"],op=meta["op"],
                      kind=meta["kind"],policy=policy,budget=k,harm=meta["harm"])
            if policy=="uniform":
                result=uniform_count(alarm,truth,price,k)
                joint=1-comb(16-sum(agree),k)/comb(16,k)
                review=1-comb(16-sum(truth),k)/comb(16,k)
                ids=""
                cost=result["seconds"]
            else:
                result=first_alarms(order,alarm,truth,price,"queries",k)
                pick=indices[:k]
                joint=int(any(agree[i] for i in pick))
                review=int(any(truth[i] for i in pick))
                ids="|".join(str(cases[i]["index"]) for i in pick)
                cost=result["seconds"]
                if policy=="observed":
                    result["seconds"]=capture+first_alarms(order,alarm,truth,wall,"queries",k)["seconds"]
            assert result["located"]<=joint+1e-9 and joint<=review+1e-9
            yield dict(**base,**result,joint=joint,review=review,indices=ids,selected_s=cost,
                       extra_s=max(0.,result["seconds"]-cost))


def aggregate(changes,subset,selection):
    ok=[x for x in changes if x["complete"]]
    picked=[x for x in changes if x[selection]]
    bad=[x for x in picked if x["harm"]]
    out=dict(phase=changes[0]["phase"],gate=changes[0]["gate"],subset=subset,selection=selection,
             attempts=len(changes),complete=len(ok),primary=len(picked),harm=len(bad),
             all_loss=sum(x["harm"] for x in ok),all_reversal=sum(x["reversal"] for x in ok),
             input_n=16*len(picked),authors=len({(x["project"],x["author"]) for x in bad}),
             ops=len({x["op"] for x in bad}),repos=len({x["project"] for x in bad}),
             losses="|".join(str(x["pr"]) for x in bad))
    for k in ("repeated","persistent","robust","adjusted","both","floor","consistent","reversal",
              "screened","avg_miss","harmful_inputs","robust_inputs","screened_inputs","alarms","aa_harms","gains"):
        out[k]=sum(x[k] for x in picked)
    out["repeated_harm"]=sum(x["repeated"] for x in bad)
    out["first_only"]=sum(x["alarm"] and not x["harm"] for x in picked)
    return out


def summaries(changes):
    for (phase,gate),items in sorted(by(changes,("phase","gate")).items()):
        subsets={"all":items,"retained":[x for x in items if x["pr"]!=76890]}
        for k in ("project","op","kind"):
            for (v,),bag in sorted(by(items,(k,)).items()):
                subsets[k+"="+v]=bag
        for k in AUX:
            subsets[k]=[x for x in items if x[k]]
        for name,bag in subsets.items():
            if bag:
                for selection in (("primary","every","guarded") if gate=="public" else ("primary",)):
                    yield aggregate(bag,name,selection)


def summaries_policy(strategies):
    for (phase,policy,k),data in sorted(by(strategies,("phase","policy","budget")).items()):
        for subset in ("all","pair"):
            bag=data if subset=="all" else [x for x in data if x["kind"]==subset]
            if not bag:
                continue
            totals={k:sum(u[k] for u in bag) for k in
                    ("harm","hit","located","miss","false","unconfirmed","alarm","joint","review",
                     "cases","selected_s","extra_s","seconds")}
            yield dict(phase=phase,subset=subset,policy=policy,budget=k,n=len(bag),**totals,
                       mean_s=totals["seconds"]/len(bag),mean_cases=totals["cases"]/len(bag),
                       joint_miss=totals["harm"]-totals["joint"],
                       joint_recall=totals["joint"]/totals["harm"] if totals["harm"] else None)


def matched(cells):
    """Matched panels keep shape, data, and all but one execution argument fixed."""
    for (phase,pr),rows in sorted(by(cells,("phase","pr")).items()):
        if pr not in (50362,40941,72225):
            continue
        field="flags" if pr==50362 else "mode"
        lookup=("m","n","inner","k","groups","t","dist","source_id","flags" if field=="mode" else "mode")
        for _,bag in sorted(by(rows,lookup).items()):
            if len(bag)==1:
                assert not bag[0]["extra"]
                continue
            x,y=sorted(bag,key=lambda z:z[field],reverse=field=="mode")
            assert not x["extra"] and (y["extra"] or pr==72225 and x["core"] and y["core"]) and x[field]!=y[field]
            out=dict(phase=phase,pr=pr,index=x["index"],control=y["index"],field=field,
                     before=x[field],after=y[field],dev=x["dev"],core=x["core"],public=x["public"],
                     valid=int(x["valid"] and y["valid"]),**{k:x[k] for k in lookup})
            if out["valid"]:
                assert all(x["prefix"+str(r)]==y["prefix"+str(r)] for r in range(3))
                out.update(ratio=x["ratio"],alt=y["ratio"],old_factor=y["old_us"]/x["old_us"],
                           new_factor=y["new_us"]/x["new_us"],same_old=int(x["old_path"]==y["old_path"]),
                           same_new=int(x["new_path"]==y["new_path"]),harm=x["harmed"],alt_harm=y["harmed"],
                           gain=x["gain"],alt_gain=y["gain"],lower=x["lower"],upper=x["upper"],
                           alt_lower=y["lower"],alt_upper=y["upper"])
                for r in range(3):
                    out["ratio"+str(r)]=x["ratio"+str(r)]
                    out["alt"+str(r)]=y["ratio"+str(r)]
            yield out


def report(root=RESULTS,dest=ROOT):
    registry=frame()
    samples=verify()
    assert len(samples)==900
    notes={x["pr"]:x for x in source_notes()}
    index={(x["pr"],x["index"]):x for x in samples}
    checks,nodes=[],[]
    runs=list(records(root,checks,nodes))
    assert len(runs)==3*2*len(samples)
    cells=[collapse(index[pr,i],bag) for (phase,pr,i),bag in sorted(by(runs,("phase","pr","index")).items())]
    assert len(cells)==2*len(samples)
    changes,public,strategies=[],[],[]
    for (phase,pr),rows in sorted(by(cells,("phase","pr")).items()):
        v=registry[pr]
        meta=dict(pr=pr,project=v["project"],author=v["source_author"],op=rows[0]["op"],kind=notes[pr]["kind"],
                  matched=notes[pr]["matched"],url=v["url"])
        assert rows[0]["dev"] and sum(bool(x["public"]) for x in rows)==meta["matched"]
        status,held=annotate(rows,meta,"dev")
        changes.append(status)
        if status["primary"]:
            strategies.extend(policy_cases(status,rows[0],held))
        if meta["matched"]:
            pub,_=annotate(rows,meta,"public")
            pub.update(anchor=status["primary"],anchor_speed=status.get("speed0"))
            public.append(pub)
    assert (len(changes),len(public))==(80,36)
    summary=list(summaries(changes+public))
    for key,result in dict(checks=checks,nodes=nodes,runs=runs,inputs=cells,changes=changes,public=public,
                           summary=summary,matched=list(matched(cells)),strategy=strategies,
                           policies=list(summaries_policy(strategies))).items():
        if result:
            write_csv(dest/f"framework_{key}.csv",result)
    return summary


if __name__=="__main__":
    for row in report():
        if row["subset"] in ("all","kind=pair") and row["selection"]=="primary":
            print(row)
