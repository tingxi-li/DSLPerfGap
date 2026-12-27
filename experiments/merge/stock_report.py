"""Rebase GroupNorm adoption on the original stock model. See STOCK.md."""
from statistics import median

from .build import RESULTS
from .graph_report import N, ROOT, STUDIES, by, cluster, confirm, extract, process, request_effect
from .model_sensitivity import envelope, label
from .stats import data, write_csv

KEYS=STUDIES["sites"]
PAIRS=(("old","all"), ("old","stock"),
       ("stock","old"), ("stock","all"), ("stock","guard"), ("stock","specialized"),
       ("all","guard"), ("all","specialized"))


def paired(r,a,b):
    assert a!=b
    z=r["samples"]
    assert r["inner"]==1 and len(r["order"])==11
    # 'old' itself can be a numerator. Alias both lists separately.
    return request_effect({"order":r["order"],"samples":{"old":z[a],"test":z[b]}},"test")


def acceptable(r, exact=False):
    return bool(r["valid"] and r["stock_strict"] and
                (not r["predictions"] or r["stock_top1"]==r["predictions"]) and
                (not exact or r["exact"]))


def groups():
    requests,checks,traces,raw=[],[],[],[]
    files=sorted((RESULTS/"sites").glob("gn-*.jsonl.gz"))
    assert len(files)==9
    for path in files:
        records=[r for r in data(path) if r.get("phase")=="full" or r["kind"]=="trace"]
        extract("sites",records,requests,checks,traces)
        raw.extend(r for r in records if r["kind"]=="time")
    stats=list(confirm(list(process(requests,"sites")),"sites"))
    compare=by(stats,KEYS)
    scores=by(checks,KEYS)
    for key,runs in by(raw,KEYS).items():
        assert key[:2]==("gn",1112)
        plans={s["arm"]:s for s in compare.pop(key)}
        scr=by(scores.pop(key),("arm",))
        assert len(runs)==N*3
        names=set(sum(PAIRS,()))|{"aa"}
        expected={(k,j) for k in (0,1,2) for j in range(N)}
        assert {(s["run"],s["request"]) for s in runs}==expected
        for k in names:
            assert len(scr[k,])==len(runs) and {(s["run"],s["request"]) for s in scr[k,]}==expected
        for a,b in PAIRS:
            involved={"old","aa","stock",a,b}
            ok=all(acceptable(q,(a=="all" and name in (a,b))) for name in involved for q in scr[name,])
            stable=bool(plans["aa"]["stable_aa"])
            context=dict(zip(KEYS,key),baseline=a,arm=b)
            recs=[]
            for q in sorted(runs,key=lambda t:(t["run"],t["request"])):
                recs.append(dict(**context,run=q["run"],request=q["request"],**paired(q,a,b)))
            measures=by(recs,("run",))
            part=[[q["ratio"] for q in measures[j,]] for j in (1,2)]
            result=envelope(part)
            e0,e1,e2=[cluster([q["ratio"] for q in measures[j,]])[0] for j in range(3)]
            reason="invalid" if not ok else ("unstable" if not stable else "")
            summary=dict(**context,valid=int(ok),stable_aa=int(stable),
                         ratio0=e0,ratio1=e1,ratio2=e2,ratio=(e1+e2)/2,**result)
            for k in ("old_us","new_us","delta"):
                summary[k]=median(median(q[k] for q in measures[j,]) for j in (1,2))
            for mode,lo,hi in (("decision","lower","upper"),("every","every_lo","every_hi"),
                               ("without_one","minus_lo","minus_hi")):
                summary[mode]=reason or label(summary[lo],summary[hi])
            if a=="old":
                assert all(summary[k]==plans[b][k] for k in (
                    "old_us","new_us","delta","lower","upper","ratio","ratio0","ratio1","ratio2"))
            yield summary,recs
    assert not compare and not scores


def main():
    full,reqs=[],[]
    for row,cases in groups():
        full.append(row)
        reqs.extend(cases)
    assert len(full)==8*len(PAIRS)
    write_csv(ROOT/"stock_effects.csv",full)
    write_csv(ROOT/"stock_requests.csv",reqs)
    print(len(full),"GroupNorm contrasts,",sum(r["valid"] and r["stable_aa"] for r in full),"eligible")


if __name__=="__main__":
    main()
