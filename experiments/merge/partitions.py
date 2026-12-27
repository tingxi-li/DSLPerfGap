"""Audit the source partitions for paired model studies.

Log a digest per content row and a digest of ordered source identities per
batch, prior to experimental perturbations. No raw text or token IDs are kept.
"""
from argparse import ArgumentParser
from collections import Counter,defaultdict
from functools import lru_cache
from hashlib import sha256
import json
from zipfile import ZipFile

from experiments.pilot.assets import DATA,MODELS,model_path,HASHES,digest
from experiments.pilot.vision_assets import CORPUS_HASH,IMAGES
from .build import HERE,RESULTS
from .design import read
from .long_design import MODELS as LONG,LENGTH,requests as meetings
from .models import directory
from .moe_design import boundary
from .site_assets import image_indices
from .stats import data,write_csv

FILE=HERE/"partitions.csv"
FAMILIES=("attention_scope","kv_history","prefill","long_prompt","request","lm_scope",
          "air_model","sites","awq","lookup","rank_local","bnb_scope","routed_models","w8")
KEYS=("recipe","model","length","batch")
TEXT=("tiny","qwen","q3","q25_3","smol17")
BATCH=(1,16,64)


def hashed(obj):
    return sha256(json.dumps(obj,separators=(",",":"),ensure_ascii=True).encode()).hexdigest()


def plan():
    """Source recipe, model, length and batch, then minimum length and split settings."""
    for model in TEXT:
        if model!="qwen":
            for n in (512,2048):
                yield "attention",model,n,1,(2048,32,8)
                yield "prompt",model,n,1,(2080,56,8)
                yield "teacher",model,n+32,1,(2080,56,8)
        if model in LONG:
            yield "meeting",model,LENGTH,1,()
        for n in (128,512,2048):
            yield "language",model,n,1,(2048,64,8)
        if model!="q25_3":
            for n in (128,512):
                yield "nf4",model,n,1,(512,56,8)
        if model in ("tiny","qwen"):
            for n in (128,512,2048):
                yield "lookup",model,n,1,(2048,24,24)
            for b,n in ((1,128),(1,2048),(4,2048)):
                yield "rank",model,n,b,(2048,24,24)
    for model in ("awq05","awq15","awq30","awq40"):
        for n in (129,255,256,257,1024):
            yield "awq",model,n,1,(1024,32,8)
    for n,b in ((128,1),(1024,4),(2048,2)):
        yield "projection","pythia",n,b,(n,24,24)
    for model in ("w8l8","w8l1","w8q15"):
        for n in (128,1000,4096,1001):
            yield "w8",model,n,1,()
    for model in (*TEXT,"w8l8","w8l1","w8q15","olmoe","qwenmoe"):
        sizes=set()
        if model in TEXT:
            sizes.update(BATCH)
            if model!="q25_3":
                sizes.update([2,4,5,32])
            if model in ("tiny","qwen"):
                sizes.update([99,128])
        elif model.startswith("w8"):
            sizes.add(32)
        else:
            sizes.update(range(1,boundary(model)+2))
        for b in sorted(sizes):
            yield "decode",model,129,b,()
    for model,params in [("resnet",[(224,1),(224,16),(288,1),(288,16)]),("bit",[(448,1),(448,4)]),
                         ("convnext",[(224,1),(224,16)]),("swin",[(224,1),(224,16)])]:
        for n,b in params:
            yield "vision",model,n,b,()
    for b in (1,16):
        yield "noise","unet",32,b,()


@lru_cache(None)
def corpus(task):
    with ZipFile(DATA/"LongBench"/"data.zip") as z:
        return sorted(map(json.loads,z.open("data/"+task+".jsonl")),key=lambda v:v["_id"])


@lru_cache(3)
def encode(key):
    from tokenizers import Tokenizer
    tk=Tokenizer.from_file(str((model_path(key) if key in MODELS else directory(key))/"tokenizer.json"))
    docs=corpus("multi_news")
    values=tk.encode_batch([x["context"] for x in docs],add_special_tokens=False)
    return {row["_id"]:v.ids[:4096] for row,v in zip(docs,values,strict=True)}


@lru_cache(1)
def vision():
    import pyarrow.parquet as pq
    assert digest(IMAGES)==CORPUS_HASH
    return pq.read_table(IMAGES,columns=["image"]).column("image")


def source(recipe,key,n,b,params,k):
    if recipe=="vision":
        images=vision()
        for group in image_indices(k,6,b):
            yield "imagenette",group,group,[sha256(images[i].as_py()["bytes"]).hexdigest() for i in group]
    elif recipe=="noise":
        for j in range(6):
            seed=302141+k*1000+b*10+j
            yield "rng",[seed],[seed],[hashed([seed,b,n])]
    elif recipe=="decode":
        from .decode_step import windows
        for batch in windows(key,k):
            group=batch[:b]
            yield ("gov_report",[t for t,_,_ in group],[[t,s] for t,s,_ in group],
                   [hashed(z) for _,_,z in group])
    elif recipe=="meeting":
        for doc,h,seq in meetings(key,k):
            assert h==hashed(seq)
            yield "qmsum",[doc],[doc],[h]
    else:
        tokens=encode(key)
        if recipe=="w8":
            docs=[x["id"] for x in read(HERE/"w8_documents.csv") if int(x["run"])==k]
        else:
            cap,offset,stride=params
            start=offset+k*stride
            docs=[i for i,v in tokens.items() if len(v)>=cap][start:start+6*(4 if recipe=="rank" else b)]
            if recipe=="rank" and b==1:
                docs=docs[::4]
        assert len(docs)==6*b
        for j in range(0,len(docs),b):
            t=docs[j:j+b]
            assert all(len(tokens[i])>=n for i in t)
            yield "multi_news",t,t,[hashed(tokens[i][:n]) for i in t]


def materialize():
    assert digest(DATA/"LongBench"/"data.zip")==HASHES["data.zip"]
    for recipe,model,n,b,params in plan():
        for fold in range(3):
            groups=list(source(recipe,model,n,b,params,fold))
            assert len(groups)==6
            for j,(origin,doc,loc,hashes) in enumerate(groups):
                assert len(doc)==len(loc)==len(hashes)==(1 if origin=="rng" else b)
                yield dict(recipe=recipe,model=model,length=str(n),batch=str(b),origin=origin,
                           fold=str(fold),request=str(j),sources=" ".join(map(str,doc)),
                           row_ids=hashed(loc),rows=" ".join(hashes),content=hashed(hashes))


def key(s):
    return s["recipe"],s["model"],int(s["length"]),int(s["batch"])


def index(items):
    table=defaultdict(dict)
    for s in items:
        f,j=int(s["fold"]),int(s["request"])
        group=table[key(s)]
        assert (f,j) not in group
        assert s["content"]==hashed(s["rows"].split())
        group[f,j]=s
    assert set(table)=={row[:4] for row in plan()}
    for k,t in table.items():
        assert set(t)=={(f,j) for f in range(3) for j in range(6)}
    return table


def document_components(groups):
    components=[]
    for group in groups:
        labels=set(group)
        assert labels
        independent=[]
        for known in components:
            if known.isdisjoint(labels):
                independent.append(known)
            else:
                labels.update(known)
        components=independent+[labels]
    return len(components)


def summary(table):
    for k,t in table.items():
        row=dict(zip(KEYS,k),corpus=t[0,0]["origin"])
        for field,label in (("sources","docs"),("rows","rows"),("content","batches")):
            folds=[Counter(a for j in range(6) for a in t[f,j][field].split()) for f in range(3)]
            size=sum(map(sum,(x.values() for x in folds)))
            union=sum(folds,Counter())
            row[label+"_unique"]=len(union)
            row[label+"_screen_overlap"]=len(folds[0].keys() & (folds[1]+folds[2]).keys())
            row[label+"_confirm_overlap"]=len(folds[1].keys() & folds[2].keys())
            row[label+"_reused_within"]=size-sum(map(len,folds))
        connections=[document_components(t[f,j]["sources"].split() for j in range(6)) for f in range(3)]
        row.update(components0=connections[0],components1=connections[1],components2=connections[2],
                   confirm_one_component=int(connections[1:]==[1,1]))
        assert not row["docs_screen_overlap"] and not row["docs_confirm_overlap"]
        yield row


def keys_for(study,records):
    """Map on-disk, pre-perturbation source IDs back to deterministic recipes."""
    c=records[1]
    assert not c.get("smoke")
    model=c.get("model",c.get("mode"))
    def find(kind):
        return [r for r in records if r["kind"]==kind]
    def spec(name,n,b,ids):
        return (name,model,n,b),ids
    if study=="attention_scope":
        for n in (512,2048):
            yield spec("attention",n,1,c["documents"])
    elif study in ("kv_history","prefill"):
        doc,=find("documents")
        for n in ((2048,) if study=="prefill" else (512,2048)):
            yield spec("attention",n,1,doc["documents"])
    elif study=="long_prompt":
        doc,=find("cases")
        yield spec("meeting",LENGTH,1,[[uid] for uid,_ in doc["docs"]])
    elif study=="request":
        for n in (512,2048):
            yield spec("prompt",n,1,c["documents"])
            yield spec("teacher",n+32,1,c["documents"])
    elif study=="lookup":
        for n in (128,512,2048):
            yield spec("lookup",n,1,c["documents"])
    elif study=="rank_local":
        doc,=find("corpus")
        for b,n in ((1,128),(1,2048),(4,2048)):
            yield spec("rank",n,b,[x[:b] for x in doc["documents"]])
    elif study=="lm_scope":
        for r in find("requests"):
            if r["path"]=="prefill":
                yield spec("language",r["tokens"],1,r["ids"])
            else:
                yield spec("decode",129,r["batch"],r["ids"])
    elif study=="sites":
        for r in find("requests"):
            if "document_ids" in r:
                yield spec("projection",r["size"],r["batch"],r["document_ids"])
            elif "seeds" in r:
                yield spec("noise",r["size"],r["batch"],[[i] for i in r["seeds"]])
            else:
                yield spec("vision",r["size"],r["batch"],r["image_ids"])
    elif study=="air_model":
        for r in find("requests"):
            yield spec("decode",129,r["batch"],r["windows"])
    elif study=="awq":
        for n in (129,255,256,257,1024):
            yield spec("awq",n,1,c["tokens"])
    elif study=="bnb_scope":
        for n in (128,512):
            yield spec("nf4",n,1,c["prefill"])
        for r in find("documents"):
            yield spec("decode",129,r["batch"],r["labels"])
    elif study=="routed_models":
        for r in find("inputs"):
            yield ("decode",r["model"],129,r["batch"]),r["metadata"]
    elif study=="w8":
        for n in (128,1000,4096,1001):
            yield spec("w8",n,1,c["prefill"])
        yield spec("decode",129,32,c["decode"])
    else:
        raise ValueError(study)


def verify_logs(table,root,partial=False):
    seen=set()
    for study in FAMILIES:
        paths=sorted((root/study).glob("*.jsonl.gz"))
        if not partial:
            assert paths, study
        for path in paths:
            if path.name.startswith(("mixed-","grid-")):
                continue
            try:
                raw=data(path)
            except (EOFError,AssertionError):
                if partial:
                    continue
                raise
            run=int(path.name.split(".")[0].split("-")[-1])
            assert run in (0,1,2)
            groups=list(keys_for(study,raw))
            assert groups
            if "run" in raw[1]:
                assert run==raw[1]["run"]
            for g,xs in groups:
                assert len(xs)==6
                for j,ids in enumerate(xs):
                    assert hashed(ids)==table[g][run,j]["row_ids"],(path,g,run,j)
                seen.add((g,run))
            yield dict(study=study,file=path.name,run=run,sets=len(groups),requests=len(groups)*6)
    if not partial:
        assert seen=={(k,f) for k in table for f in range(3)},({(k,f) for k in table for f in range(3)}-seen)


def main(args):
    if args.source:
        rows=list(materialize())
        if args.record:
            write_csv(FILE,rows)
        assert rows==read(FILE)
    t=index(read(FILE))
    samples=list(summary(t))
    log=list(verify_logs(t,RESULTS,args.partial))
    print("Partitions",len(t),"logged processes",len(log))
    for label in ("docs","rows","batches"):
        print(label,{k:sum(z[label+"_"+k]>0 for z in samples) for k in
                              ("screen_overlap","confirm_overlap","reused_within")})
    if not args.partial:
        write_csv(RESULTS/"tables/source_folds.csv",samples)
        write_csv(RESULTS/"tables/source_processes.csv",log)


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("--source",action="store_true")
    p.add_argument("--record",action="store_true")
    p.add_argument("--partial",action="store_true")
    args=p.parse_args()
    assert args.source or not args.record
    main(args)
