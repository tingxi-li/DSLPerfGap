"""Real-model and actual layer tests for the two related routing optimizations."""
from collections import defaultdict
from statistics import mean

from .build import RESULTS
from .graph_report import STUDIES,ROOT,extract,by,checks_table,confirm,process,request_effect
from .stats import data,write_csv
from .trace_report import SETTING,key,positions,totals,efficiencies,evaluate,rankings,sums

NAME="routed_models"


def predict(cases,full):
    """One layer calibrated on pass 0, repeated across homogeneous shapes."""
    observed={key(x):x for x in full if x["arm"]=="all"}
    for group,rows in by(cases,(*SETTING,"prep")).items():
        cfg=dict(zip((*SETTING,"prep"),group))
        items=sorted(rows,key=lambda x:x["layer"])
        y=observed[group[:-1]]
        curve=[c["delta0"] for c in items]
        scaled=[a*len(items) for a in curve]
        observed_us=y["delta"]
        percent=100/y["old_us"]
        valid=all(c["valid"] and c["valid_screen"] for c in items) and y["valid"] and y["stable_aa"]
        options={a:[scaled[order[0]]] for a,order in rankings(items).items()}
        options.update(uniform=scaled,zero=[0.],all=[sum(curve)])
        for strategy,test in options.items():
            pred=[x*percent for x in test]
            actual=observed_us*percent
            yield dict(**cfg,strategy=strategy,valid=int(valid),material=y["material"],
                       measured=actual,estimate=mean(pred),mae=mean(abs(x-actual) for x in pred),
                       sign=mean(int(x*actual>0) for x in pred) if y["material"] else None,
                       warn=mean(int(x>1) for x in pred),tested=len(items) if strategy=="all" else int(strategy!="zero"))


def wall(rows,full):
    eligible={key(x):x["valid"] for x in full if x["arm"]=="all"}
    for x in rows:
        assert len(x["order"])==7 and all(sorted(a)==["aa","all","old"] for a in x["order"])
        for name in ("aa","all"):
            ok=x["agreement"][name] and x["agreement"]["old"]
            yield dict(study=NAME,**dict(zip(SETTING,key(x))),run=x["run"],phase="eager",index=None,prep=None,
                       request=x["request"],layer=None,arm=name,valid=int(ok and eligible[key(x)]),exact=int(ok),
                       wall_s=0.,setup_s=0.,**request_effect(x,name))


def jumps(cases,full):
    measured={key(x)+(x["arm"],):x for x in full}
    for group,rows in by(cases,(*SETTING,"prep")).items():
        cfg=dict(zip((*SETTING,"prep"),group))
        items=sorted(rows,key=lambda x:x["layer"])
        n=len(rows)
        for arm,count in (("first",1),("quarter",n//4),("half",n//2),("all",n)):
            out=measured[group[:-1]+(arm,)]
            delta=sum(x["delta"] for x in items[:count])
            yield dict(**cfg,arm=arm,n=count,valid=int(out["valid"] and all(x["valid"] for x in items[:count])),
                       observed=out["delta"],prediction=delta,ratio=out["ratio"],
                       material=out["material"],error_pp=100*(delta-out["delta"])/out["old_us"])


def report(root=RESULTS,dest=ROOT):
    STUDIES[NAME]=SETTING
    requests,scores,traces,walls,baselines=[],[],[],[],[]
    for pr in (29354,39016):
        for keyname in ("olmoe","qwenmoe"):
            for i in range(3):
                log=data(root/NAME/f"{pr}-{keyname}-{i}.jsonl.gz")
                extract(NAME,log,requests,scores,traces)
                walls.extend(t for t in log if t["kind"]=="wall")
                baselines.extend(dict(**dict(zip(SETTING,key(t))),run=i,request=t["request"],
                                      stock=t["stock"]["rel_l2"],dynamic=t["dynamic"]["rel_l2"],
                                      top1=t["stock"]["same_top1"],predictions=t["stock"]["predictions"],
                                      unique=t["count_unique_last"]) for t in log if t["kind"]=="baseline")
    runs=list(process(requests,NAME))
    checks=list(checks_table(scores,NAME))
    summary=list(confirm(runs,NAME))
    full=[x for x in summary if x["phase"]=="full"]
    assert len(full)==(7+10)*2*7 and len(baselines)==(7+10)*2*18
    cases=list(positions(summary,runs,traces))
    assert len(cases)==(7*16+10*24)*2*2
    wall_rows=list(wall(walls,full))
    wall_runs=list(process(wall_rows,NAME))
    estimates=list(confirm(wall_runs,NAME))
    assert len(estimates)==2*2*2*2
    rules=list(evaluate(cases))
    for suffix,table in [("requests",requests),("runs",runs),("checks",checks),("summary",summary),("full",full),
                         ("baselines",baselines),("positions",cases),("totals",list(totals(cases))),
                         ("sums",list(sums(requests))),("wall_requests",wall_rows),("wall_runs",wall_runs),
                         ("wall",estimates),("policy",rules),("efficiency",list(efficiencies(rules))),
                         ("predict",list(predict(cases,full))),("scope",list(jumps(cases,full)))]:
        write_csv(dest/f"routed_{suffix}.csv",table)
    return full


if __name__=="__main__":
    for row in report():
        if row["arm"]=="all":
            print(key(row),row["valid"],row["material"],round(row["ratio"],3))
