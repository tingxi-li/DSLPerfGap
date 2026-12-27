"""Which isolated call shapes reveal losses before inspecting full-model outcomes?"""
from argparse import ArgumentParser
from collections import Counter
from math import comb
from pathlib import Path
from statistics import median

from .bias_check import decisions,get_local
from .bias_design import CACHED,DTYPES,POLICIES,PREP,check,models,priorities,sites
from .build import RESULTS
from .framework_report import compare
from .graph_report import ROOT,by
from .stats import pair,write_csv

FAMILY=264*2*2*2*2*2*3


def preflight(folder):
    check()
    count=0
    for k in models():
        obs=get_local(k,3,True,folder)
        count+=sum(map(len,obs.values()))
    print(count,"site and precision pairs")


def records(t,ref,run,dtype):
    c=dict(**t,dtype=dtype,run=run,cache=int(t["model"] in CACHED),
           elapsed=ref["elapsed"],**ref["hashes"])
    layout=ref["descriptor"]
    for phase,x in ref["times"].items():
        aa=pair(x["old"],x["aa"])
        stable=int(1/1.05<=aa["ratio"]<=1.05 or abs(aa["delta"])<2)
        for a in ("new","grid"):
            yield dict(**c,phase=phase,arm=a,aa=aa["ratio"],aa_delta=aa["delta"],stable=stable,
                       **{k+"_blocks":g[0] for k,g in layout.items()},
                       **{k+"_threads":g[1] for k,g in layout.items()},
                       **compare(x["old"],x[a],FAMILY),
                       **{"other_"+k:v for k,v in compare(x["aa"],x[a],FAMILY).items()})


def collapse(rows):
    a,b,c=sorted(rows,key=lambda x:x["run"])
    assert [z["run"] for z in (a,b,c)]==[0,1,2]
    fixed={}
    for k in ("dtype","cache","phase","arm","table","ids","target","old_blocks","old_threads",
              "new_blocks","new_threads","grid_blocks","grid_threads"):
        fixed[k],={t[k] for t in rows}
    lo=min(x[f+"lo"] for x in (b,c) for f in ("","other_"))
    hi=max(x[f+"hi"] for x in (b,c) for f in ("","other_"))
    lower=min(x[f+"delta_lo"] for x in (b,c) for f in ("","other_"))
    strict=min(x[f+"strict_lo"] for x in (b,c) for f in ("","other_"))
    drift=min(b["stable"],c["stable"])
    return dict(**sites(a["model"])[a["site"]],**fixed,lo=lo,hi=hi,delta_lo=lower,strict_lo=strict,
                stable=drift,harm=int(drift and lo>1.2),gain=int(drift and hi<1/1.10),
                adjusted=int(drift and strict>1.20),harm2=int(drift and lo>1.2 and lower>2),
                ratio=median(x["ratio"] for x in rows),delta=median(x["delta"] for x in rows),
                old_us=median(x["old_us"] for x in rows),new_us=median(x["new_us"] for x in rows),
                ratio0=a["ratio"],delta0=a["delta"],alarm=int(a["ratio"]>1.20),elapsed0=a["elapsed"])


def chance(size,hits,k):
    n=min(size,k)
    return 1-comb(size-hits,n)/comb(size,n)


def budget(rows):
    c=rows[0]
    frame=sites(c["model"])
    ranks=priorities(frame)
    leaders=ranks["first"]
    cells={x["site"]:x for x in rows}
    assert set(cells)==set(range(len(frame)))
    for method in POLICIES:
        for k in (1,2):
            n=min(k,len(leaders))
            if method=="uniform":
                def cost(q):
                    return sum(q(cells[i]) for i in leaders)*n/len(leaders)
                def any_of(q):
                    return chance(len(leaders),sum(q(cells[i]) for i in leaders),n)
                ids=""
            else:
                ids="|".join(map(str,ranks[method][:n]))
                def cost(q):
                    return sum(q(cells[i]) for i in ranks[method][:n])
                def any_of(q):
                    return int(any(q(cells[i]) for i in ranks[method][:n]))
            alarm=any_of(lambda x:x["alarm"])
            joint=any_of(lambda x:x["alarm"] and x["harm"])
            truth=any(t["harm"] for t in rows)
            yield dict(model=c["model"],dtype=c["dtype"],cache=c["cache"],policy=method,budget=k,
                       groups=len(leaders),sites=len(frame),tried=n,ids=ids,alarm=alarm,joint=joint,
                       confirmed=any_of(lambda x:x["harm"]),harm=int(truth),stable=int(all(t["stable"] for t in rows)),
                       missed=truth*(1-alarm),false=(not truth)*alarm,unverified=alarm-joint,
                       represented=cost(lambda x:x["frequency"]),seconds=cost(lambda x:x["elapsed0"]))


def policies(experiments):
    for (policy,budget_),rows in sorted(by(experiments,("policy","budget")).items()):
        for subset in ("live","cache","fp16","fp32"):
            if subset in DTYPES:
                q=[x for x in rows if not x["cache"] and x["dtype"]==subset]
            else:
                q=[x for x in rows if x["cache"]==int(subset=="cache")]
            totals={k:sum(x[k] for x in q) for k in ("tried","alarm","joint","confirmed","harm","missed","false",
                                                   "unverified","represented","sites","seconds")}
            yield dict(subset=subset,policy=policy,budget=budget_,n=len(q),**totals)


def main(root=RESULTS,dest=ROOT):
    check()
    trials=[]
    decisions_=[]
    for key in models():
        for r in range(3):
            inputs=get_local(key,r,root=root)
            for dt,entries in inputs.items():
                if not r:
                    selected=decisions(key,dt,entries)
                for t,obs in zip(sites(key),entries,strict=True):
                    trials.extend(records(t,obs,r,dt))
                    if not r:
                        i=t["site"]
                        decisions_.append(dict(**t,dtype=dt,cache=int(key in CACHED),
                            example=selected["ratios"][str(t["group"])],
                            **{"use_"+k:v[i] for k,v in selected["plans"].items()}))
    assert len(trials)==264*2*3*2*2
    cells=[collapse(seq) for _,seq in sorted(by(trials,("model","dtype","site","phase","arm")).items())]
    groups=by([t for t in cells if t["phase"]=="cold" and t["arm"]=="new"],("model","dtype"))
    raw=[r for _,items in sorted(groups.items()) for r in budget(items)]
    counts=list(policies(raw))
    overview=[]
    for key,items in sorted(by(cells,("model","dtype","phase","arm")).items()):
        model,dtype,phase,arm=key
        totals={f:sum(v[f] for v in items) for f in ("gain","harm","harm2","stable","adjusted","alarm","delta","delta0")}
        overview.append(dict(model=model,dtype=dtype,cache=int(model in CACHED),phase=phase,arm=arm,
                             n=len(items),distinct=len({q["group"] for q in items}),**totals))
    for key,items in dict(runs=trials,cases=cells,choices=decisions_,budget=raw,policy=counts,summary=overview).items():
        write_csv(dest/f"bias_local_{key}.csv",items)
    print("isolated comparisons",len(cells),"all sites by arm",Counter(x["arm"] for x in cells))


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--smoke",type=Path)
    a=p.parse_args()
    if a.smoke:
        preflight(a.smoke)
    else:
        main()
