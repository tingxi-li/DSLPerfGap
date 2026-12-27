"""Detection and position-level effects with real expert-ID traces."""
from collections import defaultdict
import math
from statistics import mean,median

import numpy as np

from .build import RESULTS
from .graph_report import STUDIES,ROOT,by,checks_table,confirm,process,cluster,extract_checks,request_effect
from .policies import uniform_count,first_alarms
from .stats import data,write_csv
from .trace_design import SHAPES,CONTEXT

SETTING=("pr","model","batch","pattern")
NAME="trace_workload"


def key(row):
    return tuple(row[k] for k in SETTING)


def extract_traces(log,requests,scores,traces):
    assert log[1]["smoke"] is False
    cfg=log[1]["shape"]
    e,k,h,n,tp,l=cfg
    model=log[1]["model"]
    assert tuple(cfg)==SHAPES[model]
    assert len(log[1]["layers"])==l
    checks={}
    settings=set()

    def cell(x):
        return x["layer"],x["request"],x["pattern"]
    for x in log:
        if x["kind"]=="trace":
            traces.append(x)
            continue
        if x["kind"]!="check":
            continue
        item=cell(x)+(x["arm"],)
        assert item not in checks
        checks[item]=info=extract_checks(NAME,x)
        scores.append(dict(study=NAME,**dict(zip(SETTING,key(x))),run=x["run"],
                           phase=x["phase"],layer=x["layer"],index=None,request=x["request"],
                           arm=x["arm"],**info))
    for x in log:
        if x["kind"]!="time":
            continue
        assert len(x["order"])==31 and all(sorted(t)==["aa","new","old"] for t in x["order"])
        assert x["pattern"] in CONTEXT and x["layer"] in log[1]["layers"]
        assert x["batch"]==e//(4*k) and x["prep"] in ("repeat","evict")
        settings.add(cell(x)+(x["prep"],))
        ref=checks[cell(x)+("old",)]
        for arm in ("aa","new"):
            c=checks[cell(x)+(arm,)]
            requests.append(dict(study=NAME,**dict(zip(SETTING,key(x))),run=x["run"],phase=x["phase"],
                                 layer=x["layer"],index=None,prep=x["prep"],request=x["request"],
                                 arm=arm,valid=int(c["valid"] and ref["valid"]),exact=c["exact"],
                                 setup_s=0.,wall_s=x["wall_s"],**request_effect(x,arm)))
    assert len(settings)==l*6*5*2 and len(checks)==l*6*5*3


def rankings(cases):
    n=len(cases)
    orders=dict(first=list(range(n)),last=list(range(n-1,-1,-1)),
                extremes=[i//2 if i%2==0 else n-1-i//2 for i in range(n)],
                fewest=sorted(range(n),key=lambda i:cases[i]["active0"]),
                most=sorted(range(n),key=lambda i:-cases[i]["active0"]))
    for order in orders.values():
        assert sorted(order)==list(range(n))
    return orders


def positions(summary,runs,traces):
    labels={}
    for trace in traces:
        labels.setdefault(key(trace)+(trace["run"],trace["layer"]),[]).append(trace)
    baseline={key(r)+(r["prep"],r["run"],r["layer"]):r for r in runs
              if r["phase"]=="experts" and r["arm"]=="new"}
    for x in summary:
        if x["phase"]!="experts" or x["arm"]!="new":
            continue
        extra={}
        for i in range(3):
            group=labels[key(x)+(i,x["layer"])]
            assert sorted(t["request"] for t in group)==list(range(6))
            extra[f"active{i}"]=mean(t["active"] for t in group)
            extra[f"min_active{i}"]=min(t["active"] for t in group)
            extra[f"check_s{i}"]=sum(t.get("check_s",0.) for t in group)
            extra[f"dl{i}"]=baseline[key(x)+(x["prep"],i,x["layer"])]["delta_lo"]
        extra.update(harm2=int(x["harm20"] and min(extra["dl1"],extra["dl2"])>2),
                     active=(extra["active1"]+extra["active2"])/2)
        yield dict(x,**extra)


def evaluate(cases):
    for setting,group in by(cases,(*SETTING,"prep")).items():
        items=sorted(group,key=lambda q:q["layer"])
        valid=all(x["valid"] and x["valid_screen"] for x in items)
        warning=[bool(x["alarm"]) for x in items]
        seconds=[x["wall_s0"]+x["check_s0"] for x in items]
        for floor in (0,2):
            truth=[bool(x["harm2" if floor else "harm20"]) for x in items]
            for budget in (1,2,3,5):
                common=dict(zip((*SETTING,"prep"),setting))
                common.update(eligible=int(valid),n_layers=len(group),floor=floor,truth=int(any(truth)),
                              n_harm=sum(truth),n_alarm=sum(warning),budget=budget)
                for name,order in rankings(items).items():
                    outcome=first_alarms(np.array([order]),warning,truth,seconds,"queries",budget)
                    yield dict(**common,strategy=name,first_layer=items[order[0]]["layer"],**outcome)
                yield dict(**common,strategy="uniform",**uniform_count(warning,truth,seconds,budget))


def totals(cases):
    for setting,items in by(cases,(*SETTING,"prep")).items():
        label=dict(zip((*SETTING,"prep"),setting))
        usable=all(t["eligible"] for t in items) if "eligible" in items[0] else all(
            t["valid"] and t["valid_screen"] for t in items)
        yield dict(**label,n=len(items),valid=int(usable),stable=sum(x["stable_aa"] for x in items),
                   gains=sum(x["gain10"] for x in items),harms=sum(x["harm20"] for x in items),
                   harms2=sum(x["harm2"] for x in items),active=mean(x["active"] for x in items),
                   min_active=min(x["active"] for x in items),
                   max_ratio=max(x["ratio"] for x in items),
                   ratio=sum(x["new_us"] for x in items)/sum(x["old_us"] for x in items),
                   old_us=sum(x["old_us"] for x in items),new_us=sum(x["new_us"] for x in items),
                   **{f"sum_ratio{i}":sum(x[f"new_us{i}"] for x in items)/
                      sum(x[f"old_us{i}"] for x in items) for i in range(3)})


def efficiencies(outcomes):
    for names,items in by(outcomes,("pr","floor","prep","budget","strategy")).items():
        common=dict(zip(("pr","floor","prep","budget","strategy"),names))
        valid=[x for x in items if x["eligible"]]
        yield dict(**common,settings=len(items),valid=len(valid),**{
            k:sum(x[k] for x in valid) for k in ("truth","hit","located","false","miss","seconds","cases")})


def sums(requests):
    """A request sum of isolated medians, never an instrumented full forward."""
    measures=(*SETTING,"prep","run","request")
    values=[]
    for group,xs in by((x for x in requests if x["arm"]=="new" and x["phase"]=="experts"),measures).items():
        old=sum(x["old_us"] for x in xs)
        new=sum(x["new_us"] for x in xs)
        values.append(dict(**dict(zip(measures,group)),valid=int(all(x["valid"] for x in xs)),
                           layers=len(xs),old_us=old,new_us=new,ratio=new/old))
    for group,xs in by(values,measures[:-1]).items():
        assert sorted(x["request"] for x in xs)==list(range(6))
        ratio,lo,hi=cluster([x["ratio"] for x in xs])
        yield dict(**dict(zip(measures[:-1],group)),valid=int(all(x["valid"] for x in xs)),n=len(xs),
                   layers=xs[0]["layers"],ratio=ratio,lo=lo,hi=hi,
                   old_us=median(x["old_us"] for x in xs),new_us=median(x["new_us"] for x in xs))


def report(root=RESULTS,dest=ROOT):
    STUDIES[NAME]=SETTING
    requests,scores,traces=[],[],[]
    for key in SHAPES:
        for i in range(3):
            extract_traces(data(root/NAME/f"{key}-{i}.jsonl.gz"),requests,scores,traces)
    assert len(traces)==13500
    runs=list(process(requests,NAME))
    summary=list(confirm(runs,NAME))
    cases=list(positions(summary,runs,traces))
    rules=list(evaluate(cases))
    aggregate=list(totals(cases))
    assert len(cases)==1500 and len(aggregate)==40
    for name,rows in [("requests",requests),("runs",runs),("summary",summary),
                      ("checks",list(checks_table(scores,NAME))),("positions",cases),("policy",rules),
                      ("efficiency",list(efficiencies(rules))),("totals",aggregate),("sums",list(sums(requests)))]:
        write_csv(dest/f"trace_{name}.csv",rows)
    return aggregate


if __name__=="__main__":
    for r in report():
        if r["prep"]=="evict":
            print(r["model"],r["pattern"],r["valid"],r["harms"],round(r["ratio"],3))
