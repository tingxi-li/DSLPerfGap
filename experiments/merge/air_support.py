"""Support, maximum, and tolerance checks per probability panel."""
from .design import read
from .graph_report import ROOT,by
from .stats import write_csv

KEYS=("study","b","v","p","distribution")
RULES=("valid","argmax","support","reference_support","exact")


def calculate(folder=ROOT):
    summary=[r for r in read(folder/"air_mechanism_summary.csv")
             if r["phase"]=="graph" and r["arm"]=="new" and r["baseline"]=="old"]
    checks=by([r for r in read(folder/"air_mechanism_checks.csv")
               if r["phase"]=="graph" and r["arm"] in ("old","new")],KEYS)
    assert len(summary)==len(checks)==168
    for r in summary:
        common={k:r[k] for k in KEYS}
        group=checks.pop(tuple(common.values()))
        old,new=([q for q in group if q["arm"]==arm] for arm in ("old","new"))
        for records in (new,old):
            assert sorted(int(x["run"]) for x in records)==[0,1,2]
        valid=all(int(q["valid"]) for q in group)
        assert int(r["valid"])==int(valid)
        xor=sum(int(q["support"]) for q in new)
        changed=sum(int(q["b"])-int(q["top1"]) for q in new)
        exact=all(int(q["exact"]) for q in new)
        assert int(r["exact"])==int(exact)
        assert not exact or not (xor or changed)
        yield dict(**common,index=r["index"],valid=int(valid),
                   argmax=int(not changed),support=int(not xor),
                   reference_support=int(all(int(q["stock_support"])==0 for q in group)),
                   exact=int(exact),excluded_checks=sum(not int(q["valid"]) for q in group),
                   loss=int(valid and int(r["harmed"])),gain=int(valid and int(r["gain"])),
                   rows=sum(int(q["b"]) for q in new),changed=changed,entries=xor,
                   affected=sum(int(q["support"])>0 for q in new),
                   maximum=max(float(q["tv_max"]) for q in new),ratio=float(r["ratio"]))
    assert not checks


def totals(cells):
    groups=[("bridge",lambda x:x["study"]=="bridge"),
            ("factorial",lambda x:x["study"]=="factorial"),
            ("p1",lambda x:x["study"]=="factorial" and x["p"]=="1.0"),
            ("p_lt1",lambda x:x["study"]=="factorial" and x["p"]!="1.0")]
    for group,test in groups:
        corpus=[cell for cell in cells if test(cell)]
        for rule in RULES:
            used=[x for x in corpus if x["valid"] and x[rule]]
            yield dict(subset=group,criterion=rule,candidates=len(corpus),admitted=len(used),
                       **{k:sum(x[k] for x in used) for k in ("rows","changed","entries","affected","loss","gain")},
                       maximum=max((x["maximum"] for x in used),default=None),
                       max_loss=max((x["maximum"] for x in used if x["loss"]),default=None))


if __name__=="__main__":
    settings=list(calculate())
    agg=list(totals(settings))
    write_csv(ROOT/"air_support.csv",settings)
    write_csv(ROOT/"air_support_counts.csv",agg)
    print(len(settings),len(agg))
