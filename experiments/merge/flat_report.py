"""K2b. Offline reconstruction of deployment-specific LayerNorm changes."""
from argparse import ArgumentParser
from pathlib import Path
from statistics import median

from .aten_check import manifest
from .build import RESULTS
from .design import read
from .flat_assets import MODELS,REPS,indices
from .flat_check import KEYS,parse
from .flat_design import CHANGE
from .flat_policy import compare,totals
from .flat_results import (differences,drivers,effects,forecasts,local_results,numeric,
                           one,placement_subsets,triple)
from .graph_report import by,ROOT
from .stats import write_csv


def inventory(root):
    sources=manifest(root)[CHANGE]
    ids=[v for r in range(3) for t in indices(r,16) for v in t]
    assert len(ids)==len(set(ids))==336
    for r in range(3):
        assert [v[0] for v in indices(r,16)]==[v[0] for v in indices(r,1)]
    return sources


def preflight(folder):
    sources=inventory(RESULTS)
    for k in MODELS:
        p,t,_,c,_=parse(folder/f"{k}-0.jsonl.gz",k,0,sources,True)
        print(k,len(p),"arms",len(t),"signatures",sum(z["valid"] for z in t),"passed",
              len(c),"outputs",sum(z["valid"] for z in c),"passed")


def agreement(plans,checks):
    for (key,layout),group in by(plans,("model","layout")).items():
        one(group,("addresses","packed","sites"))
    for group in by(checks,("run","request","batch")).values():
        one(group,("ids",))
    for group in by(checks,("model","run","request","batch","dtype")).values():
        one(group,("input",))
    for group in by(plans,(*KEYS,"arm")).values():
        triple(group)
        one(group,("vector","moments","affine"))


def main(root=RESULTS,dest=ROOT):
    sources=inventory(root)
    assert len(read(dest/"flat_matching.csv"))==len(MODELS)
    groups=[[],[],[],[],[]]
    for k in MODELS:
        for r in range(3):
            records=parse(root/"flat"/f"{k}-{r}.jsonl.gz",k,r,sources)
            for bucket,part in zip(groups,records,strict=True):
                bucket.extend(part)
    plans,definitions,local_times,checks,timing=groups
    assert len(plans)==448*3 and len(checks)==448*3*REPS
    assert len(by(plans,KEYS))==80
    agreement(plans,checks)
    local=list(local_results(definitions,local_times))
    quality=list(numeric(checks))
    runs=list(drivers(timing))
    models=list(effects(plans,quality,runs))
    budgets=list(compare(local,models))
    assert len(budgets)==80*2*8*4
    tables=dict(placements=plans,signatures=definitions,local_runs=local_times,local=local,
                checks=checks,numeric=quality,times=timing,runs=runs,models=models,
                contrasts=list(differences(timing,models)),forecast=list(forecasts(local,models)),
                subsets=list(placement_subsets(models)),policy=budgets,budgets=list(totals(budgets)))
    for k,v in tables.items():
        assert v
        write_csv(dest/f"flat_{k}.csv",v)
        print(k,len(v))


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("--smoke",type=Path)
    args=p.parse_args()
    if args.smoke:
        preflight(args.smoke)
    else:
        main()
