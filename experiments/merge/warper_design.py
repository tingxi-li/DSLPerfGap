"""Forward-only experiments on the actual Transformers TopKLogitsWarper consumption contract."""
from hashlib import sha256
from random import Random
from .build import CACHE,HERE
from .design import read

KEYS=("tiny","qwen","pythia","smol17","q25_3")
VOCAB=dict(tiny=32000,qwen=151936,pythia=50304,smol17=49152,q25_3=151936)
KS=(1,2,8,16,20,32,50,64,128,256)
PRS=(40941,45312,78409)
TASKS=("gov_report","qasper","multi_news")
CONTEXTS=("prefill","decode","two")
DOCS=HERE/"warper_documents.csv"
SOURCE=HERE/"warper_assets.csv"
HF=HERE/"warper_sources.csv"
TOKENS=CACHE/"warper_tokens"
LENGTH=512
BLOCKS=15
REPS=9
STAGES=("op","filter","model")
GROUPS=("old","aa","new")


def contexts(key):
    assert key in KEYS
    return CONTEXTS if key in ("tiny","qwen") else CONTEXTS[:2]


def spec(key,kind,k):
    assert kind in contexts(key) and k in KS
    return dict(model=key,context=kind,k=k,vocab=VOCAB[key],batch=2 if kind=="two" else 1,
                prompt=LENGTH,prefix=0 if kind=="prefill" else LENGTH-1)


def changes(k):
    return PRS if k>1 else PRS[:2]


def names(k):
    out={"native":(None,"native",True)}
    for p in changes(k):
        for a in GROUPS:
            out[f"{p}_{a}"]=(p,"new" if a=="new" else "old",True)
    out["40941_set"]=(40941,"new",False)
    return out


def name(c):
    return f'{c["model"]}.{c["context"]}.{c["k"]}'


def seed(key,r):
    return 6229835+1992921*r+KEYS.index(key)*2349073


def order(key,r):
    items=sorted(contexts(key))
    rng=Random(seed(key,r))
    rng.shuffle(items)
    seq=[]
    for kind in items:
        sizes=list(KS)
        rng.shuffle(sizes)
        seq.extend(spec(key,kind,k) for k in sizes)
    return seq


def records(key,r):
    return [x for x in read(DOCS) if x["model"]==key and int(x["run"])==r]


def documents(c,r):
    group=records(c["model"],r)
    return [[q for q in group if int(q["group"])==j and int(q["slot"])<c["batch"]] for j in range(REPS)]


def doc_order(c,r):
    js=list(range(REPS))
    Random(seed(c["model"],r)+1337*CONTEXTS.index(c["context"])+71*c["k"]).shuffle(js)
    return js


def token_hash(ids):
    return sha256(",".join(map(str,ids)).encode("ascii")).hexdigest()


def verify():
    sources=read(SOURCE)
    hf=read(HF)
    documents_=read(DOCS)
    assert len(documents_)==len(KEYS)*REPS*4*2 and {t["model"] for t in sources}==set(KEYS)
    assert {x["key"] for x in hf}=={"warper","masking","cache",*KEYS}
    assert len({t["version"] for t in hf})==1
    selection=None
    for key in KEYS:
        files=[t for t in sources if t["model"]==key]
        assert {"config.json","tokenizer.json"}<={x["file"] for x in files}
        assert all(int(t["vocab"])==VOCAB[key] and int(t["bytes"])>0 for t in files)
        assert any(x["file"].endswith(".safetensors") for x in files)
        current=[]
        ids=set()
        for r in range(4):
            rows=records(key,r)
            assert len(rows)==2*REPS
            for i,q in enumerate(rows):
                assert q["task"]==TASKS[i//6] and int(q["slot"])==i%2 and int(q["group"])==i//2
                assert q["tokens"] not in ids and len(q["tokens"])==64
                assert int(q["length"])==LENGTH
                ids.add(q["tokens"])
                current.append((q["task"],q["document"]))
        assert len(set(current))==len(current)
        if selection is None:
            selection=current
        assert selection==current
    return sources,hf
