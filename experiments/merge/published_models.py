"""A PR-level evidence chain for the original 9+8 published-panel admissions."""
from collections import Counter
from math import isfinite
from .graph_report import ROOT,by
from .design import read
from .stats import write_csv

FIRST={11053:"Tile",46170:"GroupNorm",122970:"Softmax"}
TOP=(40941,45312,78409)
SECOND={38602:"Softmax",72225:"Gather",**dict.fromkeys(TOP,"TopK")}
SIZES={11053:32,46170:20,122970:76,40941:120,45312:120,78409:108,72225:56,38602:20}
CATEGORIES=("loss","gain","bounded","unresolved","unstable","invalid")
TRANSLATE={"slower":"loss","faster":"gain","inside":"bounded"}


def compare(p,src,row,label,ratio,coordinates):
    status=TRANSLATE.get(label,label)
    assert status in CATEGORIES
    valid=status not in ("invalid","unstable")
    if valid:
        value=float(ratio)
        assert isfinite(value) and value>0
    return dict(pr=p,table=src,model=row["model"],setting=coordinates,eligible=int(valid),
                status=status,ratio=float(ratio) if valid else "",pct=100*(float(ratio)-1) if valid else "")


def links(dest,include_coat=True):
    def data(name):
        return read(dest/(name+".csv"))
    src="deployment_warning_settings"
    confirmed={t["case"]:t for t in data("later_transfer_cases")
               if t["rule"]=="primary" and int(t["pr"]) in FIRST}
    assert len(confirmed)==sum(SIZES[p] for p in FIRST)
    for t in data(src):
        p=int(t["pr"])
        if p in FIRST and t["rule"]=="primary":
            assert t["model_source"]=="git" and t["source_changed"]=="0"
            # Deployment warnings intentionally expose the initial screening measurement.
            # Use its primary classification but display the two subsequent estimates.
            actual=confirmed.pop(t["key"])
            assert (actual["model"],actual["pr"])==(t["model"],t["pr"])
            if t["label"] not in ("invalid","unstable"):
                assert t["label"]==actual["full"]
            yield compare(p,src,t,t["label"],actual["full_ratio"],t["key"])
    assert not confirmed
    src="warper_effects"
    for t in data(src):
        p=int(t["pr"])
        if p in TOP and (t["arm"],t["base"])==("new","old"):
            assert t["model_label"]==t["margin1"]
            key=f"{t['context']} batch={t['batch']} prefix={t['prefix']} k={t['k']}"
            yield compare(p,src,t,t["model_label"],1+float(t["model_pct"])/100,key)
    src="bias_full_summary"
    for t in data(src):
        if (t["arm"],t["base"],t["cache"])==("new","old","0"):
            yield compare(72225,src,t,t["label1"],1+float(t["pct"])/100,f"{t['dtype']} batch={t['batch']}")
    if include_coat:
        src="coat_models"
        for t in data(src):
            if t["layout"]=="together" and t["contrast"]=="new":
                yield compare(38602,src,t,t["label"],t["ratio"],f"{t['dtype']} batch={t['batch']} together")


def summarize(group):
    counts=Counter(t["status"] for t in group)
    assert group and set(counts)<=set(CATEGORIES)
    size=sum(counts[k] for k in CATEGORIES[:4])
    assert size==sum(t["eligible"] for t in group)
    assert len({(t["model"],t["setting"]) for t in group})==len(group)
    src,={t["table"] for t in group}
    t=dict(source=src,models=len({q["model"] for q in group}),settings=len(group),eligible=size,
           both=int(bool(counts["loss"] and counts["gain"])))
    t.update({k:counts[k] for k in CATEGORIES})
    for label in ("loss","gain"):
        selected=[q for q in group if q["status"]==label]
        t[label+"_models"]=len({q["model"] for q in selected})
    return t


def study(dest,deployments):
    previous=read(dest/"augment_panels.csv")
    bypr=by(deployments,["pr"])
    assert len(previous)==17 and len({t["url"] for t in previous})==17
    slow={int(t["pr"]) for t in previous if t["harm"]=="1"}
    assert slow==set(FIRST)|set(SECOND)=={p for (p,) in bypr}
    for t in previous:
        p=int(t["pr"])
        primary=t["sample"]=="later"
        source="review_panels" if primary else "fw_published_panels"
        r,=[q for q in read(dest/(source+".csv")) if q["pr"]==t["pr"]]
        assert t["url"]==r["url"] and r["both" if primary else "paired"]=="1"
        screen=dict(sample=t["sample"],pr=p,url=t["url"],phase=t["phase"],public=int(t["panel"]),
                    reported=float(r["reported_min" if primary else "shown_speed"]),speed=float(t["speed0"]),
                    extra=16,loss_inputs=int(t["losses"]),loss_pr=int(t["harm"]),selected=int(p in slow))
        if p in slow:
            assert (p in FIRST)==primary
            cohort=bypr[p,]
            assert len(cohort)==SIZES[p]
            screen.update(op=(FIRST if primary else SECOND)[p],**summarize(cohort))
        yield screen


def main(dest=ROOT):
    details=list(links(dest))
    summary=list(study(dest,details))
    write_csv(dest/"published_models.csv",summary)
    write_csv(dest/"published_deployments.csv",details)
    source={(v["case"],int(v["run"])):float(v["ratio"]) for v in read(dest/"later_transfer_runs.csv")
            if v["base"]=="old" and v["effect"]=="full" and int(v["pr"]) in FIRST}
    audit=[]
    for t in details:
        if t["pr"] in FIRST:
            name=t["setting"]
            q=dict(pr=t["pr"],model=t["model"],setting=name,status=t["status"],eligible=t["eligible"])
            q.update({f"ratio{r}":source[name,r] for r in range(3)})
            if t["eligible"]:
                assert abs((q["ratio1"]+q["ratio2"])/2-t["ratio"])<1.e-12
            q.update(confirmed=t["ratio"],change_pp=100*(t["ratio"]-q["ratio0"]) if t["eligible"] else "")
            audit.append(q)
    write_csv(dest/"published_estimates.csv",audit)
    for q in summary:
        if q["selected"]:
            print(q["sample"],q["pr"],q["settings"],q["eligible"],q["loss"],q["gain"])


if __name__=="__main__":
    main()
