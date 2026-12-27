"""Post-hoc decomposition of admission and localization with an outside test budget."""
from itertools import combinations
import math
import statistics as st
import numpy as np

from .analyze import DEFAULT
from .build import HERE
from .design import read,rank_grid
from .graph_report import by
from .policies import FIXED
from .quick import QUICK,subsets
from .stats import write_csv

THRESHOLDS=(1.,1.05,1.10,1.15,1.20,1.25,1.5,2.)
METRICS=("pass0","accepted_positive","accepted_other","blocked_other","passed_untested",
         "passed_inside","blocked_silent","alerted_other","in_set","same_input","no_opportunity",
         "seconds","blocked_positive","benefit_observed","benefit_rejected","benefit_kept")


def selectors(nodes,quick):
    """All rows in the pool. There is no special development case for this comparison."""
    n=len(nodes)
    assert [x["index"] for x in nodes]==list(range(n))
    q=len(quick)
    assert 0<q<=n and len(set(quick))==q
    rank_grid([dict(index=-1,rows=0,span=0,width=1,stratum="<start>")]+nodes)
    yield "quick",np.array([quick])
    for m in FIXED:
        yield m,np.array([sorted(range(n),key=lambda i:nodes[i][m])[:q]])
    yield "uniform",np.array(list(combinations(range(n),q)))


def decision(raw, labels, seconds, choice, thresholds=THRESHOLDS):
    x,z,c=map(np.asarray,(raw,labels,seconds))
    assert x.ndim==z.ndim==c.ndim==1 and len(x)==len(z)==len(c) and len(x)>0
    assert np.all(x>0) and np.all(np.isfinite(x))
    positive=bool(z.any())
    ratios=x[choice]
    stop=(ratios>1.20).any(1)
    nested=z[choice].astype(bool)
    any_inside=nested.any(1)
    located=((ratios>1.20)&nested).any(1)
    any_outside=nested.sum(1)<np.count_nonzero(z)
    gain=np.exp(-np.log(ratios).mean(1))
    # Match the guard in analyze.multi_gate also at floating-point ties.
    for level in thresholds:
        good=gain>=level
        for idx in np.flatnonzero(np.isclose(gain,level,rtol=1e-12,atol=1e-12)):
            good[idx]=1/st.geometric_mean(ratios[idx])>=level
        reference=1/st.geometric_mean(x)>=1.10 and np.max(x)<=1.20 and not positive
        for rule in ("mean","mean_and_veto"):
            keep=good if rule=="mean" else good&~stop
            out=dict(pass0=keep.mean(),accepted_positive=keep.mean()*positive,
                 accepted_other=keep.mean()*(not positive),blocked_other=(~keep).mean()*(not positive),
                 blocked_positive=(~keep).mean()*positive,
                 passed_untested=(keep&any_outside).mean(),
                 passed_inside=(keep&any_inside).mean(),
                 blocked_silent=(~keep&~stop).mean()*positive,
                 alerted_other=stop.mean()*(not positive),
                 in_set=any_inside.mean(),same_input=located.mean(),
                 no_opportunity=keep.mean()*(choice.shape[1]==len(x)),
                 seconds=c[choice].sum(1).mean(), benefit_observed=int(reference),
                 benefit_rejected=(~keep).mean()*reference,benefit_kept=keep.mean()*reference)
            yield dict(level=level,rule=rule,**out)


def analysis(dest=DEFAULT):
    groups=by([c for c in read(dest/"pairs.csv") if c["study"]=="cohort"],("id",))
    choices=by(read(QUICK),("id",))
    priors=by(read(HERE/"workloads.csv"),("id",))
    quick_check={r["id"]:r for r in read(dest/"quick_gates.csv")}
    assert groups.keys()==priors.keys()==choices.keys()
    for (key,),items in groups.items():
        items=sorted(items,key=lambda c:int(c["index"]))
        cases=sorted(priors[(key,)],key=lambda c:int(c["index"]))
        assert all(x["index"]==y["index"] and x["name"]==y["name"] and int(x["valid"])
                   for x,y in zip(items,cases,strict=True))
        inputs=[dict(index=int(x["index"]),rows=float(x["rows"]),span=float(x["span"]),
                     width=int(x["width"]),stratum=x["stratum"]) for x in cases]
        ids=[int(c["index"]) for c in choices[(key,)]]
        ratios=[float(c["ratio0"]) for c in items]
        labels=[int(c["harmed"]) for c in items]
        seconds=[float(c["seconds0"]) for c in items]
        for policy,orders in selectors(inputs,ids):
            for rec in decision(ratios,labels,seconds,orders):
                if policy=="quick" and rec["level"]==1.1 and rec["rule"]=="mean_and_veto":
                    assert rec["pass0"]==float(quick_check[key]["gate0"])
                yield dict(series=items[0]["series"],id=key,pr=items[0]["pr"],url=items[0]["url"],
                           budget=len(ids),positive=int(any(labels)),policy=policy,draws=len(orders),
                           selection=" ".join(map(str,orders[0])) if policy!="uniform" else "",**rec)


def summary(records):
    for label,rows in subsets(records):
        for (policy,level,rule),items in by(rows,("policy","level","rule")).items():
            assert len({r["id"] for r in items})==len(items)
            out=dict(subset=label,policy=policy,level=level,rule=rule,n=len(items),
                     positive=sum(q["positive"] for q in items),cases=sum(q["budget"] for q in items))
            out.update({k:sum(q[k] for q in items) for k in METRICS})
            assert math.isclose(out["accepted_positive"]+out["blocked_positive"],out["positive"])
            assert math.isclose(out["accepted_other"]+out["blocked_other"],out["n"]-out["positive"])
            yield out


def main(dest=DEFAULT):
    detail=list(analysis(dest))
    result=list(summary(detail))
    # Store per-change results for the central threshold and all aggregate curves.
    write_csv(dest/"decision_prs.csv",[x for x in detail if x["level"]==1.10])
    write_csv(dest/"decision.csv",result)
    for x in result:
        if x["subset"]=="new" and x["level"]==1.10:
            print(x["policy"],x["rule"],*(round(x[k],3) for k in ("pass0","accepted_positive",
                    "blocked_silent","same_input","benefit_observed","benefit_rejected")))


if __name__=="__main__":
    main()
