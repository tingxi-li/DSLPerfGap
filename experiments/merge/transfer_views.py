"""Fixed, interpretable denominators. All inputs come from transfer.py."""
from collections import Counter

from .design import read
from .graph_report import ROOT
from .stats import write_csv
from .transfer import CATEGORIES, classify

LEVELS=("faster","slower","inside","unresolved")
LOCAL=("faster","slower","other")


def views(all_rows):
    yield "all",all_rows
    for origin,tag in (("kv_history","distinct"),("attention_scope","released_attention")):
        selected=[x for x in all_rows if x["pr"]!="4733" and (x["pr"]!="16828" or x["study"]==origin)]
        assert len({(r["study"],r["url"]) for r in selected})==len({r["url"] for r in selected})
        yield tag,selected
        if tag=="distinct":
            for decision in ("1","0"):
                pick=[r for r in selected if r["admitted"]==decision]
                yield ("admitted" if decision=="1" else "not_admitted"),pick
                if decision=="1":
                    for flag,kind in (("True","loss"),("False","no_loss")):
                        yield "admitted_"+kind,[r for r in pick if r["outside_harm"]==flag]


def count_pr(subset):
    return len({x["url"] for x in subset})


def status(row,mode):
    assert row["status"]=="eligible"
    every=mode=="every_"
    signal=row["local2" if mode=="floor_" else "local"]
    one=row["one_every" if every else "one"]
    full=row["full_every" if every else "full"]
    intervals=("extra_min","extra_max") if every else ("extra_lo","extra_hi")
    checks=classify(signal,one,full,*(float(row[k]) for k in intervals))
    assert all(checks[k]==int(row[mode+k]) for k in CATEGORIES)
    assert signal in LOCAL and one in LEVELS and full in LEVELS
    many=int(row["active"])>1
    if not many:
        assert one==full and not checks["accumulated"] and not checks["reversed"]
    return dict(url=row["url"],local=signal,one=one,full=full,multiple=many,
                large=signal in ("faster","slower"),**checks)


def report_view(name,items,mode):
    q=[status(x,mode) for x in items if x["status"]=="eligible"]
    head=dict(view=name,rule=mode.rstrip("_") or "base")
    counts=Counter(x["status"] for x in items)
    result=dict(**head,total=len(items),prs=count_pr(items),eligible=len(q),eligible_prs=count_pr(q))
    for k in ("bypass","invalid","unstable"):
        result[k]=counts[k]
    assert result["total"]==sum(result[k] for k in ("bypass","invalid","unstable","eligible"))
    for k in ("multiple","large",*CATEGORIES):
        for key,obs in [(k,[x for x in q if x[k]])]+(
                [] if k=="multiple" else [(k+"_multi",[x for x in q if x[k] and x["multiple"]])]):
            result[key]=len(obs)
            result[key+"_prs"]=count_pr(obs)
    cells=[]
    for level,states in (("local",LOCAL),("one",LEVELS)):
        for span,subset in (("all",q),("multiple",[x for x in q if x["multiple"]])):
            tally=0
            for a in states:
                for b in LEVELS:
                    members=[x for x in subset if x[level]==a and x["full"]==b]
                    tally+=len(members)
                    urls=sorted({x["url"] for x in members})
                    cells.append(dict(**head,source=level,span=span,start=a,end=b,
                                      settings=len(members),prs=len(urls),changes=" ".join(urls)))
            assert tally==len(subset)
    return result,cells


def main(dest=ROOT):
    raw=read(dest/"transfer_settings.csv")
    totals=[]
    cross=[]
    for view,selected in views(raw):
        for mode in ("","floor_","every_"):
            summary,cells=report_view(view,selected,mode)
            totals.append(summary)
            cross.extend(cells)
    assert len(totals)==21
    write_csv(dest/"transfer_views.csv",totals)
    write_csv(dest/"transfer_transitions.csv",cross)


if __name__=="__main__":
    main()
