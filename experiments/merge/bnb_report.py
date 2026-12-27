"""Model outcomes, partial switching and actual eager timings in NF4 deployments."""
import argparse
from pathlib import Path

from .build import RESULTS
from .graph_report import STUDIES, ROOT, by, confirm, graph_study, process, request_effect
from .site_report import SETTING, report
from .stats import data, write_csv


def setting(row):
    return tuple(row[k] for k in SETTING)


def wall(files, full):
    rows = []
    validity = {setting(y)+(y["arm"],):y for y in full}
    for f in files:
        rec=data(f)
        for x in rec:
            if x["kind"]!="wall":
                continue
            assert len(x["order"])==7
            assert all(sorted(q)==["aa","all","old"] for q in x["order"])
            for arm in ("aa","all"):
                g=validity[setting(x)+(arm,)]
                check=all(x["checks"][k]["exact"] for k in ("old",arm))
                rows.append(dict(**{k:x[k] for k in SETTING},study="bnb_scope",arm=arm,
                                 phase="eager",run=x["run"],prep=None,index=None,layer=None,
                                 request=x["request"],valid=int(check and g["valid"]),
                                 exact=check,wall_s=0.,setup_s=0.,**request_effect(x,arm)))
    trials=list(process(rows,"bnb_scope"))
    result=[]
    for item in confirm(trials,"bnb_scope"):
        if item["arm"]!="all":
            continue
        g=validity[setting(item)+("all",)]
        item.update(graph_ratio=g["ratio"],graph_material=g["material"],graph_old_us=g["old_us"])
        result.append(item)
    return rows,trials,result


def summary(traces, full):
    for k, group in by(full, SETTING).items():
        arms={y["arm"]:y for y in group}
        trace=next(x for x in traces if x["run"]==0 and setting(x)==k)
        n=trace["n"]
        sig=trace["signatures"]
        path={a+"_"+p:sum(s["count"] for s in sig if s[a]==p)
              for a in ("old","new") for p in ("dequant","custom","gemv")}
        assert all(sum(path[a+"_"+p] for p in ("dequant","custom","gemv"))==n for a in ("old","new"))
        out=dict(**dict(zip(SETTING,k)),n=n,unique=len(sig),**path)
        for a in ("first","quarter","half","all","two","select"):
            x=arms[a]
            out.update({a+"_"+t:x[t] for t in ("valid","exact","material","ratio","lower","upper")})
            out[a+"_swapped"]=len(trace["plan"][a])
            out[a+"_switched"]=sum(k in trace["plan"][a] for s in sig
                                    if s["old"]!=s["new"] for k in s["sites"])
        yield out


def main(dest):
    STUDIES["bnb_scope"]=SETTING
    graphs=graph_study("bnb_scope",dest=dest)
    report(graphs,dest)
    full=[x for x in graphs["summary"] if x["phase"]=="full"]
    results=list(summary(graphs["traces"],full))
    assert len(results)==54
    times,run_times,eager=wall(sorted((RESULTS/"bnb_scope").glob("*.jsonl.gz")),full)
    assert len(eager)==24
    for name,table in (("path",results),("eager_raw",times),("eager_runs",run_times),("eager",eager)):
        write_csv(dest/f"nf4_{name}.csv",table)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--dest",type=Path,default=ROOT/"bnb")
    main(p.parse_args().dest)
