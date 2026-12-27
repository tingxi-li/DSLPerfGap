"""Populate the common A100 device templates, leaving future measurements empty."""
from hashlib import sha256
import json
from .build import HERE
from .design import read
from .graph_report import ROOT,STUDIES
from .match import PLANS
from .model_sensitivity import PRIMARY
from .stats import write_csv

ARMS=dict(cohort="A",history="B",dispatch="C",lineage="D",native="E",replication="F")
FUTURE=("gh200","rtx6000_ada")


def fingerprint(key):
    return sha256(json.dumps(key,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()


def extend(fields):
    return {**{"a100_"+k:v for k,v in fields.items()},
            **{f"{dev}_{k}":"" for dev in FUTURE for k in fields}}


def grid(folder,replica=False):
    path=folder/"replication" if replica else folder
    candidates=read(path/"pairs.csv")
    if not replica:
        candidates+=read(path/"native_cells.csv")
    evidence={(x["arm"],x["id"]):x for x in read(path/"evidence.csv")}
    plans={(s,p["id"],p["index"]):p for s,stem in PLANS.items() if (s=="replication")==replica
           for p in read(HERE/(stem+".csv"))}
    assert len(plans)==len(candidates)
    for r in candidates:
        study,i,j=r["study"],r["id"],r["index"]
        meta=evidence[ARMS[study],i]
        p=plans.pop((study,i,j))
        assert r["pr"]==meta["pr"] and r["name"]==p["name"] and int(r["dev"])==int(int(p["minimum"])==0)
        key=dict(arm=meta["arm"],url=meta["url"],id=i,index=j,name=p["name"])
        valid=int(r["valid"])
        gain=r.get("gain") if study=="native" else r.get("certified_gain")
        outcome="missing" if not valid else "loss" if int(r["harmed"]) else "gain" if int(gain) else "other"
        eligible=int(meta["admitted"])
        assert not eligible or valid and int(meta["complete"])
        report=dict(complete=meta["complete"],admitted=eligible,valid=valid,raw_label=outcome,
                    ratio1=r["ratio1"] if valid else "",ratio2=r["ratio2"] if valid else "",
                    counted=int(r["harmed"]) if eligible and not int(r["dev"]) else "")
        yield dict(**key,pr=meta["pr"],operation=meta["operation"],dev=r["dev"],inputs=PLANS[study]+".csv",
                   fingerprint=fingerprint(dict(**key,arguments=json.loads(p["params"]))),**extend(report))
    assert not plans


def models(folder):
    for r in read(folder/"model_baselines.csv"):
        if not int(r["primary"]):
            continue
        s=r["study"]
        assert r["arm"]==PRIMARY[s]
        context={field:r[field] for field in STUDIES[s]}
        if s=="lookup":
            # 'real' is used on the local op rows. Full uses unperturbed requests.
            assert not context["pattern"]
        key=dict(study=s,**context,arm=r["arm"])
        report=dict(stable=r["stable_aa"],valid=r["valid"],ratio1=r["ratio1"],ratio2=r["ratio2"],
                    main=r["main_material"],both=r["both_material"])
        yield dict(**key,fingerprint=fingerprint(key),**extend(report))


def validate(rows,n):
    assert len(rows)==len({x["fingerprint"] for x in rows})==n
    assert all(v=="" for row in rows for k,v in row.items() if any(k.startswith(tag+"_") for tag in FUTURE))


def main(folder=ROOT):
    kernels=[*grid(folder),*grid(folder,True)]
    workloads=list(models(folder))
    validate(kernels,1483)
    validate(workloads,281)
    assert len({r["url"] for r in kernels})==122
    write_csv(folder/"device_kernels.csv",kernels)
    write_csv(folder/"device_models.csv",workloads)
    print("A100",len(kernels),"planned input rows",len(workloads),"primary model settings")


if __name__=="__main__":
    main()
