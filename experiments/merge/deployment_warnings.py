"""What can one warning per URL tell us about individual deployments?"""
from collections import Counter,defaultdict
from math import isclose
from statistics import mean

from .build import RESULTS
from .deployment_signals import first,flags,later,link
from .design import read
from .graph_report import ROOT,by
from .policies import POLICIES
from .stats import write_csv

LOCAL=("local20","local20us","local_band","single_site","complete")
REVIEW=tuple("review_"+a for a in (*POLICIES,"all"))
CATEGORIES=("faster","inside","slower","unresolved","invalid","unstable","bypass")
TOTALS=("selected","eligible","decided","adverse","other","gains_if_no_misses","misses_if_no_gains_flagged",
        "conflict","conflict_direct","floor","caught","missed","warn_gain","warn_inside",
        "warn_other","warn_unresolved","err","alerts","n_forecast","abs_sum","signed_sum")


def response(k,row):
    if k in ("always","never"):
        return int(k=="always")
    s=row[k]
    assert s is not None and 0<=s<=1
    return s


def count(z,method,opposed):
    """One PR. 'other' contains only outcomes included in the stated comparison."""
    n=Counter(t["label"] for t in z)
    assert set(n)<=set(CATEGORIES)
    kept=[t for t in z if t["status"]=="eligible"]
    assert len(kept)==sum(n[k] for k in ("faster","inside","slower","unresolved"))
    adverse=n["slower"]
    other=n["faster"]+(0 if opposed else n["inside"])
    warned=defaultdict(float)
    for t in kept:
        warned[t["label"]]+=response(method,t)
    caught=warned["slower"]
    missed=adverse-caught
    block=warned["faster"]+(0 if opposed else warned["inside"])
    err=missed+block
    controls=method in ("always","never",*REVIEW)
    if controls:
        assert len({response(method,t) for t in z})==1
        assert err>=min(adverse,other)-1e-10
    x=[t["signed_error"] for t in kept if t["signed_error"] is not None]
    return dict(selected=len(z),eligible=len(kept),**{k:n[k] for k in CATEGORIES},decided=adverse+other,
                adverse=adverse,other=other,conflict=int(adverse>0 and other>0),
                conflict_direct=int(adverse>0 and n["faster"]>0),floor=min(adverse,other),
                misses_if_no_gains_flagged=adverse if n["faster"] else 0,gains_if_no_misses=n["faster"] if adverse else 0,
                caught=caught,missed=missed,warn_gain=warned["faster"],warn_inside=warned["inside"],
                warn_other=block,warn_unresolved=warned["unresolved"],err=err,alerts=sum(warned.values()),
                n_forecast=len(x),abs_sum=sum(map(abs,x)),signed_sum=sum(x))


def ratio(a,b):
    return a/b if b else None


def accuracy(out):
    return dict(rate=ratio(out["err"],out["decided"]),bound=ratio(out["floor"],out["decided"]),
                recall=ratio(out["caught"],out["adverse"]),
                warn_rate=ratio(out["warn_other"],out["other"]),
                lose_gain=ratio(out["warn_gain"],out["faster"]),
                mae=ratio(out["abs_sum"],out["n_forecast"]),
                bias=ratio(out["signed_sum"],out["n_forecast"]))


def combined(changes):
    out={k:sum(t[k] for t in changes) for k in (*TOTALS,*CATEGORIES)}
    process=dict(**out,**accuracy(out),prs=len(changes))
    for k in ("selected","eligible","decided","other","adverse","n_forecast","faster"):
        process["prs_"+k]=sum(bool(t[k]) for t in changes)
    for item in ("rate","bound","recall","warn_rate","lose_gain","mae","bias"):
        v=[t[item] for t in changes if t[item] is not None]
        process["equal_"+item]=mean(v) if v else None
    assert isclose(out["missed"]+out["caught"],out["adverse"])
    assert isclose(out["err"],out["missed"]+out["warn_other"])
    return process


def summarize(table):
    panels=[]
    urls=[]
    for (panel,rule),group in sorted(by(table,("panel","rule")).items()):
        for gate in ("admitted","all"):
            g=[t for t in group if gate=="all" or t["admitted"]]
            for case in ("all","multiple","source","clocks"):
                selected=[t for t in g if case=="all" or (case=="multiple" and t["sites"]>1)
                          or (case=="source" and not t["source_changed"]) or (case=="clocks" and t["comparable"])]
                for opposed in (0,1):
                    tag=dict(panel=panel,rule=rule,gate=gate,subset=case,opposed=opposed)
                    methods=["never","always",*LOCAL]
                    if gate=="admitted":
                        methods.extend(REVIEW)
                    if case=="clocks":
                        methods.append("projected")
                    for method in methods:
                        if not selected:
                            continue
                        particulars=[]
                        for (url,),v in sorted(by(selected,("url",)).items()):
                            m=count(v,method,opposed)
                            z=dict(**tag,method=method,pr=v[0]["pr"],url=url,**m,**accuracy(m))
                            particulars.append(z)
                        urls.extend(particulars)
                        panels.append(dict(**tag,method=method,**combined(particulars)))
    return urls,panels


def main(root=RESULTS,dest=ROOT):
    nodes=read(dest/"model_settings.csv")
    authors=flags(read(dest/"frontier_inventory.csv"),read(dest/"frontier_alarms.csv"))
    table=list(link(nodes,[*first(root),*later(dest)],authors))
    assert len(table)==1082 and len({s["url"] for s in table})==20
    assert sum(t["source_changed"] for t in table)==96
    assert sum(not t["comparable"] for t in table)==72
    for t in table:
        assert not t["sites"] or t["comparable"]==int(t["forecast"] is not None)
    urls,panels=summarize(table)
    for key,v in (("settings",table),("prs",urls),("summary",panels)):
        write_csv(dest/f"deployment_warning_{key}.csv",v)
        print(key,len(v))
    for q in panels:
        if q["rule"]=="primary" and q["gate"]=="admitted" and q["subset"]=="all" and not q["opposed"]:
            print(q["panel"],q["method"],q["adverse"],q["caught"],q["warn_gain"],q["warn_inside"],q["floor"])


if __name__=="__main__":
    main()
