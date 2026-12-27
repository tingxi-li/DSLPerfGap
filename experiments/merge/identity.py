"""Post-hoc sensitivity to repeated argument tuples on the public grid."""
from collections import defaultdict
from itertools import product
import json

from .analyze import DEFAULT
from .build import HERE
from .design import read
from .match import PLANS, encoded
from .stats import write_csv


def classes(cells, inputs):
    assert cells.keys()==inputs.keys()
    groups=defaultdict(list)
    for key, row in sorted(cells.items()):
        params=dict(inputs[key])
        params.pop("name",None)
        groups[key[:2],encoded(params)].append(key)
    for keys in groups.values():
        anchor=[k for k in keys if int(cells[k]["dev"])]
        assert len(anchor)<=1
        yield keys,anchor or keys


def map_rows(cells, groups):
    for keys, options in groups:
        anchor=options[0][-1]
        for key in keys:
            r=cells[key]
            yield dict(**{k:r[k] for k in
                          ("study","pr","id","index","name","dev","certified_gain","harmed")},
                       group_n=len(keys),first=anchor,choice=int(key in options),
                       shared_dev=int(any(int(cells[k]["dev"]) for k in keys)))


def evaluate(cells, choices, edges):
    kept={k[1:] for k in choices}
    prs=defaultdict(list)
    for key in choices:
        prs[key[1]].append(cells[key])
    keep=[r for r in edges if all((int(r["id"]),int(r[x])) in kept for x in ("a","b"))]
    by_code=lambda field: len({r["id"] for r in keep if int(r[field])})
    allowed=[g for g in prs.values() if next(int(c["admitted"]) for c in g if int(c["dev"]))]
    held=[[r for r in g if not int(r["dev"])] for g in allowed]
    assert all(held) and all(int(c["valid"]) for k,c in cells.items() if k[0]=="cohort")
    return dict(tasks=len(prs),cells=len(choices),admitted=len(allowed),
                held=sum(map(len,held)),gain=sum(int(r["certified_gain"]) for g in held for r in g),
                loss=sum(int(r["harmed"]) for g in held for r in g),
                harm_pr=sum(any(int(r["harmed"]) for r in g) for g in held),
                all_gain=sum(all(int(r["certified_gain"]) for r in g) for g in held),
                held_s=sum(float(r["seconds0"]) for g in held for r in g),
                eligible=by_code("single"),edges=len(keep),sensitive=by_code("sensitive"),
                reversal=by_code("stable_reversal"))


def key(r):
    return r["study"],int(r["id"]),int(r["index"])


def main(dest=DEFAULT):
    complete={(r["study"],int(r["id"])) for r in read(dest/"match_prs.csv")}
    inputs={(arm,int(r["id"]),int(r["index"])):json.loads(r["params"]) for arm,part in PLANS.items()
            for r in read(HERE/(part+".csv")) if (arm,int(r["id"])) in complete}
    cells={key(r):r for part in ("pairs","native_cells") for r in read(dest/(part+".csv"))
           if key(r)[:2] in complete}
    for k,c in cells.items():
        if k[0]=="native":
            c["certified_gain"]=c["gain"]
    groups=list(classes(cells,inputs))
    table=list(map_rows(cells,groups))
    write_csv(dest/"identity_map.csv",table)
    summary=[]
    for arm in sorted(set(k[0] for k in cells)):
        g=[(ids,opts) for ids,opts in groups if ids[0][0]==arm]
        summary.append(dict(study=arm,changes=len({ids[0][1] for ids,opts in g}),
                            original=sum(len(ids) for ids,opts in g),distinct=len(g),
                            duplicates=sum(len(ids)>1 for ids,opts in g),
                            repeated_dev=sum(len(ids)-len(opts) for ids,opts in g)))
    write_csv(dest/"identity_totals.csv",summary)
    edges=[r for r in read(dest/"match_edges.csv") if r["study"]=="cohort" and int(r["single"])]
    original=sorted(k for k in cells if k[0]=="cohort")
    result=[dict(version="original",choices="",**evaluate(cells,original,edges))]
    opts=[opt for ks,opt in groups if ks[0][0]=="cohort"]
    for seq,selected in enumerate(product(*opts),1):
        vote=" ".join(f"{k[1]}/{k[2]}" for k,options in zip(selected,opts,strict=True) if len(options)>1)
        result.append(dict(version=seq,choices=vote,**evaluate(cells,selected,edges)))
    write_csv(dest/"identity_sensitivity.csv",result)
    print(summary,len(result)-1,"representative choices")


if __name__=="__main__":
    main()
