"""M2b. Contiguous prefixes of held-out real VCSum contexts, both Qwen models."""
from argparse import ArgumentParser
from hashlib import sha256
from random import Random
import json
from zipfile import ZipFile

from experiments.pilot.assets import DATA,HASHES,digest

from .build import HERE
from .design import read
from .lm_design import cdiv,paged,parts
from .score_path_assets import definition,hashed,tokenizer
from .stats import write_csv

MODELS=("q3","qwen")
FULL=("old","aa","first","half","new","restore","stock")
LOCAL=("old","aa","new","restore")
CASES={3465:([(n,n) for n in (63,64,65,127,128,129,512,1024,4096)]+
             [(n,q) for n in (1024,4096) for q in (2,64,128)]+
             [(n,1) for n in (64,1024,4096)]),
       3510:([(n,1) for n in (64,65,128,512,1024,4096,9216)]+
             [(64,64),(128,128),(4096,4096),(1024,128)])}
PAGE=64
REPS=5
MAXLEN=9216
DOCS=HERE/"backend_docs.csv"
GRID=HERE/"backend_grid.csv"
BLOCKS={"local":31,"full":15}
LIMITS={"local":.002,"full":.005}
LABELS={"local":LOCAL,"full":FULL}


def corpus():
    db=DATA/"LongBench/data.zip"
    assert digest(db)==HASHES["data.zip"]
    with ZipFile(db) as archive:
        docs=sorted(map(json.loads,archive.open("data/vcsum.jsonl")),key=lambda z:z["_id"])
    assert len(docs)==len({z["_id"] for z in docs})==200
    return docs


def sample():
    excluded=[t for k in ("score_path_docs","long_docs") for t in read(HERE/(k+".csv"))]
    used={t["context_sha"] for t in excluded}
    reject={t["doc"] for t in excluded}
    tokens={k:tokenizer(k) for k in MODELS}
    prefixes={k:set() for k in MODELS}
    taken=0
    for v in corpus():
        txt=v["context"]
        uid=v["_id"]
        sha=sha256(txt.encode()).hexdigest()
        if sha in used or uid in reject:
            continue
        z=dict(doc=uid,context_sha=sha,run=taken%3,request=taken//3)
        for k,tok in tokens.items():
            values=tok.encode(txt,add_special_tokens=False).ids
            if len(values)<MAXLEN or hashed(values[:63]) in prefixes[k]:
                break
            z[k]=hashed(values[:MAXLEN])
            z[k+"_63"]=hashed(values[:63])
            z[k+"_length"]=len(values)
        else:
            yield z
            used.add(sha)
            for k in MODELS:
                prefixes[k].add(z[k+"_63"])
            taken+=1
            if taken==3*REPS:
                return
    raise ValueError(taken)


def documents():
    table=read(DOCS)
    assert len(table)==3*REPS
    for attr in ("doc","context_sha","q3","q3_63","qwen","qwen_63"):
        assert len({v[attr] for v in table})==len(table)
    for j,z in enumerate(table):
        assert [int(z[v]) for v in ("run","request")]==[j%3,j//3]
    return table


def load_docs(k,r):
    tok=tokenizer(k)
    orig={z["_id"]:z["context"] for z in corpus()}
    out=[]
    for z in documents():
        if int(z["run"])!=r:
            continue
        text=orig[z["doc"]]
        assert sha256(text.encode()).hexdigest()==z["context_sha"]
        values=tok.encode(text,add_special_tokens=False).ids[:MAXLEN]
        assert hashed(values)==z[k] and hashed(values[:63])==z[k+"_63"]
        out.append((z["doc"],values))
    return out


def grid(k):
    info=definition(k)
    tasks=[]
    for pr,items in CASES.items():
        assert len(items)==len(set(items))
        for n,q in items:
            h,kv,d=[info[j] for j in ("heads","kv","width")]
            assert 0<q<=n<=MAXLEN and MAXLEN<=info["limit"]
            active=(q==1)==(pr==3510)
            blocks,split=parts(paged(1,n,h=h,k=kv,d=d,page=PAGE))
            assert blocks==kv and split==64
            tasks.append(dict(model=k,index=len(tasks),pr=pr,active=int(active),n=n,q=q,prefix=n-q,
                       dtype="fp16",heads=h,kv=kv,width=d,layers=info["layers"],
                       pages=cdiv(n,PAGE)+1,mode="decode" if q==1 else "prefill" if q==n else "chunk"))
    return tasks


def seed(k,r):
    return 7360502+r*1112233+MODELS.index(k)*4171992


def order(k,r):
    rows=grid(k)
    Random(seed(k,r)).shuffle(rows)
    return rows


def request_order(k,r,n,q):
    items=list(range(REPS))
    Random(seed(k,r)+n*1000039+q).shuffle(items)
    return items


def assignment(arm,layers):
    if arm in ("first","half"):
        m=1 if arm=="first" else layers//2
        return ("new",)*m+("old",)*(layers-m)
    return ("old" if arm=="aa" else arm,)*layers


def verify():
    jobs=[t for k in MODELS for t in grid(k)]
    assert read(GRID)==[{k:str(v) for k,v in t.items()} for t in jobs]
    assert len(jobs)==58 and sum(t["active"] for t in jobs)==44
    return jobs


if __name__=="__main__":
    cli=ArgumentParser()
    cli.add_argument("--record",action="store_true")
    menu=list(sample())
    if cli.parse_args().record:
        write_csv(DOCS,menu)
        write_csv(GRID,[t for k in MODELS for t in grid(k)])
    assert documents()==[{k:str(v) for k,v in t.items()} for t in menu]
    print("Qwen settings",len(verify()),"contexts",len(menu))
