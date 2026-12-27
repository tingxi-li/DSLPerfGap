"""Cross one confirmed loss with a nearest gain on the same PR, post hoc."""
from argparse import ArgumentParser
from collections import defaultdict
from itertools import product
import json

from .analyze import DEFAULT
from .build import HERE
from .design import read
from .match import PLANS,encoded
from .stats import write_csv

PAIR=HERE/"cross_pairs.csv"
GRID=HERE/"cross_design.csv"
VALID=HERE/"cross_inputs.csv"


def selection(dest=DEFAULT):
    out=[]
    losses=read(dest/"match_losses.csv")
    active={(r["study"],r["id"]) for r in losses}
    structures={(arm,r["id"],int(r["index"])):set(flatten(json.loads(r["params"])))
                for arm in ("cohort","history","native") for r in read(HERE/(PLANS[arm]+".csv")) if (arm,r["id"]) in active}
    for x in losses:
        if x["study"] in ("cohort","history") and not int(x["admitted"]):
            continue
        assert x["study"] in ("cohort","history","native") and x["nearest"] and x["dev"]=="0"
        at=(x["study"],x["id"])
        gain=min(j for j in map(int,x["nearest"].split())
                 if structures[*at,j]==structures[*at,int(x["index"])])
        out.append(dict(study=x["study"],id=x["id"],pr=x["pr"],url=x["url"],admitted=x["admitted"],
                        loss=x["index"],gain=gain,fields=x["fields_to_gain"],ties=x["nearest"]))
    assert len(out)==21 and len({r["url"] for r in out})==9
    return out


def flatten(raw):
    a=dict(raw)
    a.pop("name",None)
    if "shape" in a:
        for j,value in enumerate(a.pop("shape")):
            a[f"extent_{j}"]=value
        a["axis"],=a.pop("axes")
    if "seq_lens" in a:
        q,kv=zip(*a.pop("seq_lens"),strict=True)
        a["kv_vector"]=list(kv)
        for j,value in enumerate(q):
            a[f"query_{j}"]=value
    return a


def restore(z):
    a=dict(z)
    if "extent_0" in a:
        a["shape"]=[a.pop(k) for k in sorted(a) if k.startswith("extent_")]
        a["axes"]=[a.pop("axis")]
    if "query_0" in a:
        q=[a.pop(k) for k in sorted(a) if k.startswith("query_")]
        a["seq_lens"]=[list(x) for x in zip(q,a.pop("kv_vector"),strict=True)]
    return a


def exclude(pr,row):
    if pr==1112 and row["num_channels"]%row["num_groups"]:
        return "channel count not divisible by groups"
    if pr==16828:
        seq=row["seq_lens"]
        if not all(1<=q<=k for q,k in seq):
            return "invalid Q/KV lengths"
        assert len(seq)*max((k+row["block_size"]-1)//row["block_size"] for q,k in seq)<=row["num_blocks"]
        assert row["num_query_heads"]%row["num_kv_heads"]==0
    if pr==13321:
        assert row["k"] in (128,1024) and row["k"]%row["group_size"]==0 and row["n"]%128==0
        assert row["topk"]<=row["e"] and not row["is_down"]
        if row["m"]*row["topk"]>6*row["e"]:
            return "exceeds CUDA dispatch threshold"
    if pr==6818:
        assert row["top_k"]<=row["num_experts"]
    return ""


def design(pairs):
    params=defaultdict(dict)
    for arm in ("cohort","history","native"):
        for x in read(HERE/(PLANS[arm]+".csv")):
            a=json.loads(x["params"])
            a.pop("name",None)
            params[arm,int(x["id"])][int(x["index"])]=a
    grid,valid=[],[]
    numbering=defaultdict(dict)
    for p in pairs:
        study,i,pr=p["study"],int(p["id"]),int(p["pr"])
        a=params[study,i]
        loss,gain=a[int(p["loss"])],a[int(p["gain"])]
        assert sum(loss[k]!=gain[k] for k in loss)==int(p["fields"])
        u,v=flatten(loss),flatten(gain)
        assert u.keys()==v.keys() and restore(u)==loss and restore(v)==gain
        factors=sorted(k for k in u if u[k]!=v[k])
        assert factors
        name=study+"_"+str(i)
        for bits in product((0,1),repeat=len(factors)):
            flipped=[k for k,b in zip(factors,bits,strict=True) if b]
            row=restore(u|{k:v[k] for k in flipped})
            exc=exclude(pr,row)
            js=[j for j,r in a.items() if r==row]
            assert len(js)<=1
            common=dict(dataset=name,study=study,id=i,pr=pr)
            info=dict(**common,index="",original=js[0] if js else "",params=encoded(row))
            if not exc:
                keys=numbering[name]
                if info["params"] not in keys:
                    keys[info["params"]]=len(keys)
                    valid.append(dict(info,index=keys[info["params"]]))
                info["index"]=keys[info["params"]]
            if not flipped or len(flipped)==len(factors):
                assert not exc and info["original"]==int(p["gain" if flipped else "loss"])
            grid.append(dict(**info,loss=p["loss"],gain=p["gain"],factors=" ".join(factors),
                             mask="".join(map(str,bits)),changed=" ".join(flipped),distance=len(flipped),
                             exclusion=exc))
    return grid,valid


def check(rows,path,record):
    if record:
        assert not path.exists()
        write_csv(path,rows)
    assert [{k:str(v) for k,v in r.items()} for r in rows]==read(path)


def main(record=False,reselect=False):
    pairs=selection() if record or reselect else read(PAIR)
    grid,valid=design(pairs)
    for rows,path in ((pairs,PAIR),(grid,GRID),(valid,VALID)):
        check(rows,path,record)
    for d in sorted(set(z["dataset"] for z in valid)):
        z=[x for x in valid if x["dataset"]==d]
        print(d,z[0]["pr"],len(z),"cells,",sum(r["original"]=="" for r in z),"new",
              sum(r["dataset"]==d and bool(r["exclusion"]) for r in grid),"skipped")
    print(len(pairs),"pairs",len(grid),"combinations",len(valid),"unique valid")


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--record",action="store_true")
    p.add_argument("--reselect",action="store_true",help="Check original A100 timing-based selection")
    main(**vars(p.parse_args()))
