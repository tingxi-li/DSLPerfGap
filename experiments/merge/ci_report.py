"""Analyze CI-mode and full SGLang benchmark reproductions."""
from collections import Counter, defaultdict
from statistics import geometric_mean

from .analyze import DEFAULT, THRESH, DEV
from .build import RESULTS
from .stats import data, pair, write_csv


def trial(log, r):
    assert log[1]["metadata"]["pr"] == "25775" and not log[1]["smoke"]
    cases = defaultdict(list)
    for x in log:
        if x["kind"] in ("check","capture_check","nodes","timer","time"):
            cases[x["index"]].append(x)
    assert sorted(cases) == list(range(240))
    for idx, rows in cases.items():
        checks = [x for x in rows if x["kind"] in ("check","capture_check")]
        assert len(checks)==4
        main, = [x for x in rows if x["kind"] == "check"]
        nodes, = (x["kinds"] for x in rows if x["kind"]=="nodes")
        timer = {x["arm"]:x["us"][0] for x in rows if x["kind"]=="timer"}
        valid = all(x["valid"] for x in checks)
        base = dict(index=idx,run=r,ci=int(main["ci"]),tokens=main["tokens"],experts=main["experts"],
                    k=main["k"],valid=int(valid),same_ids=int(main["same_ids"]),
                    torch_ids_old=main["checks"]["old"]["oracle_id_diff"],
                    torch_ids_new=main["checks"]["new"]["oracle_id_diff"],
                    old_nodes=nodes["old"].count(0),new_nodes=nodes["new"].count(0))
        assert all(t==0 for group in nodes.values() for t in group)
        yield dict(**base,mode="script",old_us=timer["old"],new_us=timer["new"],
                   ratio=timer["new"]/timer["old"])
        times = [x for x in rows if x["kind"]=="time"]
        assert sorted(x["prep"] for x in times)==["evict","repeat"]
        for row in times:
            assert len(row["order"]) == 31 and all(sorted(a)==["aa","new","old"] for a in row["order"])
            s = row["samples"]
            yield dict(**base,mode=row["prep"],aa=pair(s["old"],s["aa"])["ratio"],
                       **pair(s["old"],s["new"]))


def report(folder=RESULTS, dest=DEFAULT):
    rows, groups, summary = [], defaultdict(list), []
    for r in range(3):
        rows.extend(trial(data(folder/"ci_router"/f"router-{r}.jsonl.gz"),r))
    for x in rows:
        groups[x["index"],x["mode"]].append(x)
    assert len(groups)==720 and len(rows)==2160
    for (idx,mode), cells in groups.items():
        a,b,c = cells
        assert (a["run"],b["run"],c["run"]) == (0,1,2)
        assert len({(j["old_nodes"],j["new_nodes"]) for j in cells})==1
        info = {k:a[k] for k in ("index","mode","tokens","experts","k","ci","old_nodes","new_nodes")}
        ok = all(j["valid"] for j in cells)
        info.update(valid=int(ok),ratio0=a["ratio"],ratio1=b["ratio"],ratio2=c["ratio"],
                    ratio=(b["ratio"]+c["ratio"])/2,old_us=(b["old_us"]+c["old_us"])/2,
                    new_us=(b["new_us"]+c["new_us"])/2,torch_diff=sum(j["torch_ids_old"]+j["torch_ids_new"] for j in cells))
        if mode!="script":
            lo,hi=min(b["lo"],c["lo"]),max(b["hi"],c["hi"])
            info.update(lower=lo,upper=hi,gain=int(ok and hi<=1/DEV),harm=int(ok and lo>THRESH),
                        aa=max(abs(b["aa"]-1),abs(c["aa"]-1)))
        summary.append(info)
    contrasts=[]
    for mode in ("script","evict","repeat"):
        for name, choose in [("ci",lambda x:x["ci"]),("full",lambda x:True),
                             ("changed",lambda x:x["experts"]==512),
                             ("control",lambda x:x["experts"]!=512)]:
            a = [x for x in summary if x["mode"]==mode and choose(x)]
            ok=[x for x in a if x["valid"]]
            counts=Counter((x["old_nodes"],x["new_nodes"]) for x in a)
            row=dict(mode=mode,scope=name,n=len(a),valid=len(ok),nodes=str(dict(counts)))
            if mode!="script":
                row.update(harm=sum(x["harm"] for x in ok),gain=sum(x["gain"] for x in ok))
            if ok:
                for r in range(3):
                    ratios=[x[f"ratio{r}"] for x in ok]
                    g=1/geometric_mean(ratios)
                    row.update({f"gain{r}":g,f"worst{r}":max(ratios),
                                f"admit{r}":int(len(ok)==len(a) and g>=DEV and max(ratios)<=THRESH)})
            contrasts.append(row)
    for name, items in [("runs",rows),("cases",summary),("by_path",contrasts)]:
        write_csv(dest/f"router_{name}.csv",items)
    return contrasts


if __name__=="__main__":
    for row in report():
        print(row)
