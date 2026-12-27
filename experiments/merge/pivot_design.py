"""Frozen Qasper groups and a two-element top-p intervention."""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
from math import ceil,log2
import random

from experiments.pilot.assets import model_path,DATA,HASHES,digest
from .build import HERE
from .design import read
from .partitions import corpus,hashed
from .stats import write_csv

MODELS=("tiny","qwen")
LENGTH=129
MANIFEST=HERE/"qasper.csv"
EPS=2**-20
LEVELS=(2,4,8,12,16,18)
SIZES=(32000,152064)
N=16
PAPERS=8


def tokens(name,docs):
    from tokenizers import Tokenizer
    enc=Tokenizer.from_file(str(model_path(name)/"tokenizer.json"))
    values=enc.encode_batch([t["context"] for t in docs],add_special_tokens=False)
    return {t["_id"]:v.ids for t,v in zip(docs,values,strict=True)}


def groupings():
    assert digest(DATA/"LongBench"/"data.zip")==HASHES["data.zip"]
    docs=corpus("qasper")
    tables=[tokens(k,docs) for k in MODELS]
    unique=set()
    eligible=[]
    for d in docs:
        label=sha256(d["context"].encode()).hexdigest()
        if label in unique:
            continue
        unique.add(label)
        mid=d["_id"]
        if min(len(t[mid]) for t in tables)>=N*LENGTH:
            eligible.append((mid,label))
    assert (len(docs),len(unique),len(eligible))==(200,148,145)
    selected=eligible[:18*PAPERS]
    for j,(mid,label) in enumerate(selected):
        row=dict(doc=mid,sha=label,run=(j//PAPERS)%3,request=j//(3*PAPERS),rank=j%PAPERS)
        for k,table in zip(MODELS,tables):
            seq=table[mid]
            total=len(seq)//LENGTH
            ids=[round(i*(total-1)/(N-1))*LENGTH for i in range(N)]
            assert len(set(ids))==N and ids[-1]+LENGTH<=len(seq)
            row[k]=" ".join(map(str,ids))
            row[k+"_hashes"]=" ".join(hashed(seq[i:i+LENGTH]) for i in ids)
        yield row


def verify_groups():
    known=read(MANIFEST)
    assert len(known)==PAPERS*18
    for name in ("doc","sha"):
        assert len(set(v[name] for v in known))==len(known)
    for k in MODELS:
        assert len({z for row in known for z in row[k+"_hashes"].split()})==len(known)*N
    assert Counter((int(z["run"]),int(z["request"])) for z in known)=={
        (r,q):PAPERS for r in range(3) for q in range(6)}
    for z in known:
        for k in MODELS:
            pos=list(map(int,z[k].split()))
            assert len(pos)==len(z[k+"_hashes"].split())==N
            assert min(b-a for a,b in zip(pos,pos[1:]))>=LENGTH
    return known


def slots(model,fold):
    table=verify_groups()
    for j in range(6):
        rows=[z for z in table if (int(z["run"]),int(z["request"]))==(fold,j)]
        assert list(map(int,(r["rank"] for r in rows)))==list(range(PAPERS))
        chunks=[]
        for r in rows:
            picks=list(zip(map(int,r[model].split()),r[model+"_hashes"].split(),strict=True))
            random.Random(78371+int(r["rank"])+100*j+10000*fold).shuffle(picks)
            chunks.append([(r["doc"],x,key) for x,key in picks])
        yield [chunks[i][s] for s in range(N) for i in range(PAPERS)]


def batches(model,fold):
    import torch
    assert digest(DATA/"LongBench"/"data.zip")==HASHES["data.zip"]
    texts=tokens(model,corpus("qasper"))
    for items in slots(model,fold):
        out=[texts[label][pos:pos+LENGTH] for label,pos,_ in items]
        assert all(len(x)==LENGTH and hashed(x)==k for x,(_,_,k) in zip(out,items,strict=True))
        yield torch.tensor(out,dtype=torch.long)


def iteration_count(level):
    """One final pass after the upper pivot first reaches the runner-up."""
    high=.5+EPS
    second=.5-2.**-level
    low=0.
    i=0
    while low<second:
        low=(2*high+low)/3
        i+=1
    return i+1


def row(v,level):
    import numpy as np
    assert v in SIZES and level in LEVELS
    tail=v-3
    scale=1<<ceil(log2(tail))
    out=np.full(v,EPS/scale,dtype=np.float32)
    out[3:3+scale-tail]*=2
    out[:3]=[.5+EPS,.5-2.**-level,2.**-level-2*EPS]
    assert out.astype(np.float64).sum()==1 and min(out[:3])>out[3]>0 and out[0]>.5
    return out


def cases():
    for v in SIZES:
        for b in (1,99):
            for k in LEVELS:
                for which in (("first","last","all") if b!=1 and k!=2 else ("first",)):
                    yield dict(vocab=v,batch=b,level=k,which=which,p=.5)
            for k in (2,18):
                yield dict(vocab=v,batch=b,level=k,which="first",p=1.)


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("--record",action="store_true")
    a=p.parse_args()
    source=[{k:str(v) for k,v in r.items()} for r in groupings()]
    if a.record:
        write_csv(MANIFEST,source)
    assert source==verify_groups()
    print(len(source),"papers",len(list(cases())),"counterfactuals")
    for model in MODELS:
        for r in range(3):
            xs=list(batches(model,r))
            assert all(tuple(y.shape)==(128,129) for y in xs)
    for v in SIZES:
        for k in LEVELS:
            assert int((row(v,k)!=row(v,2)).sum())==int(k!=2)*2
