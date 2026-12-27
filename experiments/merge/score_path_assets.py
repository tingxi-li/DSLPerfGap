"""K3b. Disjoint meeting contexts for four local causal language models."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from zipfile import ZipFile

from experiments.pilot.assets import DATA,HASHES,MODELS as ORIGIN,digest,fetch
from .build import HERE
from .design import read
from .models import directory,resources
from .stats import write_csv

MODELS=("p70","pythia","qwen","q3")
MODELDATA=HERE/"score_path_models.csv"
DOCUMENTS=HERE/"score_path_docs.csv"
TARGET=3
MAXLEN=9217
P70=("EleutherAI/pythia-70m","a39f36b100fe8a5377810d56c3f4789b9c53ac42")
P70_HASH="ebfa4e2f18696ebd83716a0d39fe2c025f2ff8483f72a83ca59c475692fc9d15"
PINNED=("config.json","tokenizer.json","model.safetensors")


def folder(k):
    if k in ("p70","qwen"):
        return DATA/(P70[0] if k=="p70" else ORIGIN[k][0]).split("/")[-1]
    return directory(k)


def model_record(k):
    if k=="p70":
        repo,revision=P70
        expected=P70_HASH
    elif k=="qwen":
        repo,revision,_=ORIGIN[k]
        expected=HASHES[k]
    else:
        meta,=[x for x in resources()[k] if x["file"]=="model.safetensors"]
        repo,revision,expected=(meta[z] for z in ("repo","revision","sha256"))
    path=folder(k)
    meta=json.loads((path/"config.json").read_text())
    heads=meta["num_attention_heads"]
    d=meta.get("head_dim",meta["hidden_size"]//heads)
    files={f:digest(path/f) for f in PINNED}
    assert files["model.safetensors"]==expected
    return dict(model=k,repo=repo,revision=revision,files=json.dumps(files,sort_keys=True),
                family=meta["model_type"],heads=heads,kv=meta.get("num_key_value_heads",heads),
                width=d,layers=meta["num_hidden_layers"],vocab=meta["vocab_size"],
                limit=meta["max_position_embeddings"])


def definition(k):
    v,=[v for v in read(MODELDATA) if v["model"]==k]
    return {t:(int(s) if t in ("heads","kv","width","layers","vocab","limit") else s) for t,s in v.items()}


def corpus():
    db=DATA/"LongBench/data.zip"
    assert digest(db)==HASHES["data.zip"]
    with ZipFile(db) as f:
        rows=sorted(map(json.loads,f.open("data/qmsum.jsonl")),key=lambda v:v["_id"])
    assert len({r["_id"] for r in rows})==len(rows)==200
    return rows


def hashed(seq):
    return sha256(json.dumps(seq,separators=(",",":")).encode()).hexdigest()


def tokenizer(k):
    from tokenizers import Tokenizer
    return Tokenizer.from_file(str(folder(k)/"tokenizer.json"))


def sample():
    earlier=read(HERE/"long_docs.csv")
    rejected={v["doc"] for v in earlier}
    used={v["context_sha"] for v in earlier}
    tokens={k:tokenizer(k) for k in MODELS}
    prefixes={k:set() for k in MODELS}
    taken=0
    for record in corpus():
        sha=sha256(record["context"].encode()).hexdigest()
        if record["_id"] in rejected or sha in used:
            continue
        z=dict(run=taken%3,request=taken//3,doc=record["_id"],context_sha=sha)
        for k,tok in tokens.items():
            seq=tok.encode(record["context"],add_special_tokens=False).ids
            if len(seq)<MAXLEN or hashed(seq[:1024]) in prefixes[k]:
                break
            z[k]=hashed(seq[:MAXLEN])
            z[k+"_short"]=hashed(seq[:1024])
            z[k+"_length"]=len(seq)
        else:
            if taken<3*TARGET:
                yield z
            for k in MODELS:
                prefixes[k].add(z[k+"_short"])
            used.add(sha)
            taken+=1
    assert taken>=3*TARGET
    print("Distinct candidates",taken)


def requests(k,r):
    tok=tokenizer(k)
    docs={v["_id"]:v for v in corpus()}
    out=[]
    for x in read(DOCUMENTS):
        if int(x["run"])==r:
            assert int(x["request"])==len(out)
            content=docs[x["doc"]]["context"]
            assert sha256(content.encode()).hexdigest()==x["context_sha"]
            values=tok.encode(content,add_special_tokens=False).ids[:MAXLEN]
            assert hashed(values)==x[k] and hashed(values[:1024])==x[k+"_short"]
            out.append((x["doc"],values))
    assert len(out)==TARGET
    return out


def ensure(record):
    if not record:
        for f in PINNED:
            fetch(*P70,f)
    for path,table in ((MODELDATA,[model_record(k) for k in MODELS]),(DOCUMENTS,list(sample()))):
        if record:
            write_csv(path,table)
        assert read(path)==[{k:str(z) for k,z in x.items()} for x in table]
        print(path.name,len(table))


if __name__=="__main__":
    cli=ArgumentParser()
    cli.add_argument("--record",action="store_true")
    ensure(cli.parse_args().record)
