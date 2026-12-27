"""Reconstruct the long prompt sample from pinned, disjoint meeting contexts."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from zipfile import ZipFile

from experiments.pilot.assets import DATA,HASHES,digest
from .build import HERE
from .design import read
from .models import directory
from .stats import write_csv

LENGTH=8192
MODELS=("q25_3","q3","smol17")
GEOMETRY=dict(q25_3=(16,2,128),q3=(16,8,128),smol17=(32,32,64),extra=(32,8,128))
FOLDS=3
TARGET=6
HISTORY={r["pr"]:r for r in read(HERE/"long_history.csv")}
TAGS={r["arm"]:r["commit"] for r in read(HERE/"long_tags.csv")}
ARMS=("old","aa","new","skip","before_split","split","causal","tag090")
GRID=ARMS
UNIFIED="vllm/attention/ops/triton_unified_attention.py"


def group():
    p=DATA/"LongBench/data.zip"
    assert digest(p)==HASHES["data.zip"]
    with ZipFile(p) as z:
        rows=sorted(map(json.loads,z.open("data/qmsum.jsonl")),key=lambda r:r["_id"])
    assert len(rows)==200
    return rows


def encoder(key):
    from tokenizers import Tokenizer
    return Tokenizer.from_file(str(directory(key)/"tokenizer.json"))


def fingerprint(values):
    # A digest of ids avoids distributing any tokenized document.
    return sha256(json.dumps(values,separators=(",",":")).encode()).hexdigest()


def sampling():
    encoders={k:encoder(k) for k in MODELS}
    seen={k:set() for k in MODELS}
    accepted=0
    for doc in group():
        item=dict(doc=doc["_id"],context_sha=sha256(doc["context"].encode()).hexdigest())
        for key,tok in encoders.items():
            ids=tok.encode(doc["context"],add_special_tokens=False).ids
            if len(ids)<LENGTH or fingerprint(ids[:LENGTH]) in seen[key]:
                break
            item[key]=fingerprint(ids[:LENGTH])
        else:
            for key in MODELS:
                seen[key].add(item[key])
            if accepted<FOLDS*TARGET:
                yield dict(run=accepted%FOLDS,request=accepted//FOLDS,**item)
            accepted+=1
    print("Distinct eligible contexts",accepted)
    assert accepted>=FOLDS*TARGET


def requests(key,run):
    pool={r["_id"]:r["context"] for r in group()}
    tok=encoder(key)
    rows=[r for r in read(HERE/"long_docs.csv") if int(r["run"])==run]
    assert [int(r["request"]) for r in rows]==list(range(TARGET))
    for item in rows:
        doc=pool[item["doc"]]
        assert item["context_sha"]==sha256(doc.encode()).hexdigest()
        seq=tok.encode(doc,add_special_tokens=False).ids[:LENGTH]
        assert len(seq)==LENGTH and fingerprint(seq)==item[key]
        yield item["doc"],item[key],seq


def grid():
    for geometry,(h,kv,d) in GEOMETRY.items():
        for t in (512,2048,8000,LENGTH):
            suffixes=(1,2,128,t//2,t) if t!=8000 else (t,)
            for n in suffixes:
                yield dict(shape=geometry,heads=h,kv=kv,d=d,length=t,chunk=n)


def tiles(t,n,h,kv,page=32):
    assert t%page==0 and 0<n<=t and h%kv==0 and h//kv in (1,2,4,8)
    bq=16//(h//kv)
    blocks=(n+bq-1)//bq
    base=blocks*(t//page)*kv
    cut=sum((min(t,t-n+j*bq)+page-1)//page for j in range(1,blocks+1))*kv
    assert 0<cut<=base
    return dict(active=blocks*kv,tiles=base,retained=cut,fraction=cut/base)


def verify():
    assert set(TAGS)==set(GRID)-{"new","aa","skip"}
    tab=read(HERE/"long_docs.csv")
    assert len(tab)==18 and len(set((z["run"],z["request"]) for z in tab))==18
    for f in ("doc","context_sha",*MODELS):
        assert len(set(z[f] for z in tab))==18
    assert len(list(grid()))==64
    for v in grid():
        tiles(v["length"],v["chunk"],v["heads"],v["kv"])


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("--record",action="store_true")
    opts=p.parse_args()
    if opts.record:
        write_csv(HERE/"long_docs.csv",list(sampling()))
    verify()
    for model in MODELS:
        assert all(len(list(requests(model,k)))==TARGET for k in range(FOLDS))
