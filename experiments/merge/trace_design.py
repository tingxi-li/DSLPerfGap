"""Fixed selection of prompt groups using only metadata and row counts."""
from collections import Counter
import hashlib
import json
from zipfile import ZipFile

import numpy as np

from .build import HERE
from .design import read
from .stats import write_csv
from .trace_assets import FAMILIES,paths,verify

# E, k, hidden, intermediate, TP, MoE layers
SHAPES={
    "gptoss":(128,4,2880,720,4,36),
    "qwen3moe":(128,8,2048,768,1,48),
    "qwen36":(256,8,2048,512,1,40),
    "dsv2lite":(64,6,2048,1408,1,26),
}
CONTEXT=("prefix","suffix","early","late","iid")
SELECTED="trace_groups.csv"


def index(key):
    e,k,h,n,tp,layers=SHAPES[key]
    sources=verify(key)
    meta,npz=paths(key)
    obj=json.loads(meta.read_text())
    assert obj["rows_check_failures"]==0 and len(obj["requests"])==1200
    assert (len(obj["moe_layers"]),obj["num_experts"],obj["top_k"])==(layers,e,k)
    lens={}
    with ZipFile(npz) as f:
        for name in f.namelist():
            with f.open(name) as src:
                assert np.lib.format.read_magic(src)==(1,0)
                shape,_,dtype=np.lib.format.read_array_header_1_0(src)
                assert dtype==np.dtype("uint16") and shape[1:]==(layers,k)
                lens[name[:-4]]=shape[0]
    choices={}
    for row in obj["requests"]:
        req=row["req"]
        counts=[lens.get(f"ids_{req}_{phase}",0) for phase in ("prefill","decode")]
        assert sum(counts)==row["routed_rows"]
        if counts[0]>=8 and counts[1]>=1:
            choices.setdefault(row["prompt_id"],row)
    return choices


def priority(pid):
    return hashlib.sha256(("a100-moe-472181/"+pid).encode()).hexdigest()


def generate():
    cohorts={key:index(key) for key in FAMILIES}
    shared=set.intersection(*(set(z) for z in cohorts.values()))
    assert len(shared)==972
    tags={}
    for pid in shared:
        tag,={(c[pid]["domain"],c[pid]["split"]) for c in cohorts.values()}
        tags[pid]=tag
    for r in range(3):
        for j,dom in enumerate(("math","chat","code")):
            split="holdout" if r else "calib"
            pool=sorted((k for k,v in tags.items() if v==(dom,split)),key=priority)
            n=len(pool)
            half=pool if r==0 else pool[:n//2] if r==1 else pool[n//2:]
            assert len(half)>=16
            for i,pid in enumerate(half[:16]):
                yield dict(run=r,request=j*2+i//8,slot=i%8,domain=dom,split=split,eligible=n,
                           digest=priority(pid),**{k:cohorts[k][pid]["req"] for k in FAMILIES})


def trace(key,r):
    e,k,h,n,tp,layers=SHAPES[key]
    m=e//(4*k)
    members=read(HERE/SELECTED)
    assert len(members)==len({x["digest"] for x in members})==144
    groups=[x for x in members if int(x["run"])==r]
    meta,npz=paths(key)
    obj=json.loads(meta.read_text())
    prompts={str(d["req"]):d["prompt_id"] for d in obj["requests"]}
    entries=[]
    with np.load(npz,allow_pickle=False) as arrays:
        for j in range(6):
            group=[x for x in groups if int(x["request"])==j]
            assert len(group)==8 and [int(x["slot"]) for x in group]==list(range(8))
            assert all(priority(prompts[x[key]])==x["digest"] for x in group)
            ids=[x[key] for x in group[:m]]
            start=arrays[f"ids_{ids[0]}_prefill"]
            other=[arrays[f"ids_{i}_decode"] for i in ids]
            take=dict(prefix=start[:m],suffix=start[-m:],
                      early=np.stack([x[0] for x in other]),late=np.stack([x[-1] for x in other]))
            for a in take.values():
                assert a.shape==(m,layers,k) and a.min()>=0 and a.max()<e
                assert np.all(np.diff(np.sort(a,axis=-1),axis=-1)>0)
            entries.append((ids,take))
    return entries,obj["moe_layers"]


if __name__=="__main__":
    items=list(generate())
    write_csv(HERE/SELECTED,items)
    print(Counter((x["domain"],x["run"]) for x in items))
    for key in FAMILIES:
        for i in range(3):
            trace(key,i)
        print(key,"valid")
