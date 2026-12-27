"""Fill the later model and eight-call templates for A100 only."""
from dataclasses import asdict
from hashlib import sha256

from . import mix_design as mixture, mix_decode_design as decode
from .build import HERE
from .design import read
from .devices import fingerprint,extend,validate
from .graph_report import ROOT
from .later_contexts import menu
from .stats import write_csv

PLANS={
    "zoo_replay":("zoo_requests.csv","zoo_index.csv"),
    "flat":("flat_models.csv","flat_sites.csv","flat_design.py"),
    "guard":("guard_requests.csv","guard_sites.csv"),
    "score_path":("score_path_models.csv","score_path_docs.csv"),
    "score_fp":("score_path_models.csv","score_path_docs.csv"),
    "gat":("gat_assets.csv","gat_grid.csv"),
    "backend":("backend_docs.csv","backend_grid.csv"),
}


def sources():
    return {s:fingerprint({p:sha256((HERE/p).read_bytes()).hexdigest() for p in names})
            for s,names in PLANS.items()}


def later_inputs():
    refs=sources()
    for c in menu():
        yield dict(case=c.case,**asdict(c),plans=" ".join(PLANS[c.study]),plan_sha=refs[c.study])


def later(folder):
    table={t["case"]:t for t in read(folder/"later_transfer_cases.csv") if t["rule"]=="primary"}
    for k in later_inputs():
        z=table.pop(k["case"])
        # The local phase name belongs to the plan. A classification with
        # the same column name is present in eligible transfer records.
        assert all(str(k[n])==z[n] for n in k if n not in ("local","plans","plan_sha"))
        key=dict(**k,url=z["url"],frame=z["frame"])
        info={name:z[name] for name in ("status","admitted","model_stable","local_stable","valid",
                                          "local_ratio","one_ratio","full_ratio","extra_ratio")}
        for n in ("local","one","full"):
            info[n]=z[n] if z["status"]=="eligible" else ""
        yield dict(**key,fingerprint=fingerprint(key),**extend(info))
    assert not table


def designs():
    for name,p in (("mix",mixture),("mix_decode",decode)):
        for m in p.MODELS:
            request=[x for x in read(p.DATA) if x.get("model",m)==m]
            assert len(request)==(96 if m in ("q3","tiny") else 1536)
            rows=[(r,g,list(p.trials(m,r,g))) for r in range(3) for g in p.order(m,r)]
            assert len(rows)==12 and all(len(z)==112 for _,_,z in rows)
            yield dict(study=name,model=m,pr=p.PR[m],axis=p.AXIS[m],first=p.VALUES[m][0],last=p.VALUES[m][1],
                       plan=p.DATA.name,manifest_sha=fingerprint(request),schedule_sha=fingerprint(rows))


def sequences(folder):
    links={r["model"]:r for r in read(folder/"model_pairs.csv") if r["mixed"] and r["rule"]=="primary"}
    assert len(links)==4
    for d in designs():
        m=d["model"]
        pr=links[m]
        assert int(pr["pr"])==d["pr"]
        for t in read(folder/(d["study"]+"_effects.csv")):
            if t["model"]!=m:
                continue
            key=dict(**d,url=pr["url"],k=t["k"],style=t["style"],contrast=t["contrast"])
            info={k:t[k] for k in ("valid","stable","material","sign","pct","delta","run1","run2","low","high")}
            yield dict(**key,fingerprint=fingerprint(key),**extend(info))


def main(folder=ROOT):
    a=list(later(folder))
    b=list(sequences(folder))
    validate(a,314)
    validate(b,324)
    write_csv(folder/"device_later_models.csv",a)
    write_csv(folder/"device_sequences.csv",b)
    print("A100",len(a),"additional models",len(b),"sequences")


if __name__=="__main__":
    main()
