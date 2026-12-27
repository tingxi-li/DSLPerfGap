"""Exploratory re-pairing after seeing the full prefix experiment.

Change one denominator in each individual timing block before computing
request medians. Preserve the measured A/A comparison against Git old.
No timing samples, gates or population denominators are changed.
"""
from .build import RESULTS
from .graph_report import ROOT, N, by, cluster, request_effect
from .stats import data, write_csv

CHOICES=("old","u1","m64","m64u1")
CANDIDATES=("new","hybrid")
ALL={*CHOICES,*CANDIDATES,"aa"}


def rebase(measure,base,candidate):
    samples=measure["samples"]
    return request_effect(dict(measure,samples={"old":samples[base],"alt":samples[candidate]}),"alt")


def observations(records):
    docs=records[2]["documents"]
    assert len(docs)==len(set(doc[0] for doc in docs))==N
    checks={}
    measures={}
    for x in records:
        if x["kind"] not in ("check","time"):
            continue
        key=x["chunk"],x["request"]
        assert x["phase"]=="full" and x["length"]==2048 and x["pr"]==16828
        if x["kind"]=="check":
            k=(*key,x["arm"])
            assert k not in checks
            ref=x["reference"]
            ok=ref["finite"] and ref["rel_l2"]<=.005 and x["parent_exact"] is not False
            assert x["passed"]==ok
            checks[k]=x
        else:
            assert key not in measures
            assert set(x["samples"])==ALL and len(x["order"])==11
            assert all(len(row)==len(ALL) and set(row)==ALL for row in x["order"])
            measures[key]=x
    assert set(measures)=={(c,i) for c in (1,2,128) for i in range(N)}
    assert set(checks)=={(*key,v) for key in measures for v in ALL}
    for (chunk,i),x in sorted(measures.items()):
        info=dict(model=x["model"],chunk=chunk,run=x["run"],request=i,doc=docs[i][0])
        for base in CHOICES:
            a=checks[chunk,i,base]
            for candidate in CANDIDATES:
                b=checks[chunk,i,candidate]
                yield dict(**info,base=base,arm=candidate,valid=int(a["passed"] and b["passed"]),
                           baseline_exact=int(a["pair"]["exact"]),arm_exact=int(b["pair"]["exact"]),
                           base_agrees_top1=int(a["top1"]),arm_agrees_top1=int(b["top1"]),
                           agrees_with_stock=int(a["top1"] and b["top1"]),
                           **rebase(x,base,candidate))


def summarize(items):
    keys=("model","chunk","base","arm")
    for k,group in sorted(by(items,keys).items()):
        runs=by(group,("run",))
        assert len(group)==3*N and len(set(x["doc"] for x in group))==len(group)
        tests=[]
        for i in range(3):
            g=runs[i,]
            assert {x["request"] for x in g}==set(range(N))
            tests.append(cluster([q["ratio"] for q in g]))
        lo=min(x[1] for x in tests[1:])
        hi=max(x[2] for x in tests[1:])
        valid=all(x["valid"] for x in group)
        filtered=[x for x in group if x["run"] and x["agrees_with_stock"]]
        yield dict(zip(keys,k),n=len(group),valid=int(valid),lower=lo,upper=hi,
                   ratio=(tests[1][0]+tests[2][0])/2,ratio0=tests[0][0],ratio1=tests[1][0],ratio2=tests[2][0],
                   base_exact=sum(x["baseline_exact"] for x in group),
                   arm_exact=sum(x["arm_exact"] for x in group),same_top1=len(filtered),
                   min_same_top1=min((x["ratio"] for x in filtered),default=None),
                   max_same_top1=max((x["ratio"] for x in filtered),default=None),
                   worse=int(valid and lo>1.01),better=int(valid and hi<.99))


def report(root=RESULTS,dest=ROOT):
    detail=[]
    for i in range(3):
        for model in ("q25_3","tiny"):
            detail.extend(observations(data(root/"prefill"/f"{model}-{i}.jsonl.gz")))
    summaries=list(summarize(detail))
    assert len(detail)==864 and len(summaries)==48
    write_csv(dest/"prefill_paired.csv",detail)
    write_csv(dest/"prefill_denominator.csv",summaries)
    return summaries


if __name__=="__main__":
    print(len(report()),"same-block full-model contrasts")
