"""Recreate numeric input IDs locally. Only document IDs and digests go into the study."""
from argparse import ArgumentParser
from hashlib import file_digest,sha256
from importlib.metadata import version
import inspect
import json
from random import Random
from zipfile import ZipFile

from tokenizers import Tokenizer
import transformers
from transformers import DynamicCache,TopKLogitsWarper,masking_utils
from transformers.models import gpt_neox,llama,qwen2
from experiments.pilot.assets import CORPUS,DATA,MODELS,HASHES,model_path

from .design import read
from .models import resources,directory
from .stats import write_csv
from .warper_design import DOCS,HF,KEYS,LENGTH,REPS,SOURCE,TASKS,TOKENS,VOCAB,token_hash,verify


def digest(f):
    with open(f,"rb") as s:
        return file_digest(s,"sha256").hexdigest()


def source(key):
    return model_path(key) if key in MODELS else directory(key)


def archive(key):
    home=source(key)
    config=json.loads((home/"config.json").read_text())
    assert config["vocab_size"]==VOCAB[key] and config["max_position_embeddings"]>=LENGTH
    if key in MODELS:
        repo,ref,_=MODELS[key]
        expected={"model.safetensors":HASHES[key]}
    else:
        items=resources()[key]
        repo,ref=items[0]["repo"],items[0]["revision"]
        expected={t["file"]:t["sha256"] for t in items}
    out=[]
    for p in sorted(home.iterdir()):
        if not p.name.endswith((".json",".safetensors")):
            continue
        h=digest(p)
        if p.name in expected:
            assert h==expected[p.name]
        out.append(dict(model=key,vocab=VOCAB[key],repo=repo,revision=ref,file=p.name,bytes=p.stat().st_size,sha256=h))
    assert set(expected)<={v["file"] for v in out}
    return out


def sources():
    impl=inspect.getsource(TopKLogitsWarper.__call__)
    assert impl.count("torch.topk(scores, top_k)[0][..., -1, None]")==1
    assert impl.count("scores.masked_fill(indices_to_remove, self.filter_value)")==1
    items=dict(warper=TopKLogitsWarper,masking=masking_utils,cache=DynamicCache,
               tiny=llama.LlamaForCausalLM,smol17=llama.LlamaForCausalLM,
               qwen=qwen2.Qwen2ForCausalLM,q25_3=qwen2.Qwen2ForCausalLM,pythia=gpt_neox.GPTNeoXForCausalLM)
    for key,value in items.items():
        mod=inspect.getmodule(value)
        yield dict(key=key,module=mod.__name__,version=version("transformers"),
                   sha256=digest(mod.__file__),source=sha256(inspect.getsource(value).encode()).hexdigest())


def sample():
    path=DATA/"LongBench/data.zip"
    assert digest(path)==HASHES["data.zip"]
    tok={key:Tokenizer.from_file(str(source(key)/"tokenizer.json")) for key in KEYS}
    seen={key:set() for key in KEYS}
    out={key:[] for key in KEYS}
    data={key:[] for key in KEYS}
    with ZipFile(path) as bag:
        for j,task in enumerate(TASKS):
            rows=sorted(map(json.loads,bag.open(f"data/{task}.jsonl")),key=lambda t:t["_id"])
            Random(775918+319*j).shuffle(rows)
            i=0
            for row in rows:
                # Restrict to a common set of distinct full prefixes, irrespective of tokenizer.
                text=row["context"]
                values={k:v.encode(text,add_special_tokens=False).ids[:LENGTH] for k,v in tok.items()}
                if min(map(len,values.values()))<LENGTH or any(token_hash(v) in seen[k] for k,v in values.items()):
                    continue
                r,z=divmod(i,6)
                group=3*j+z//2
                for key,ids in values.items():
                    assert 0<=min(ids) and max(ids)<VOCAB[key]
                    code=token_hash(ids)
                    seen[key].add(code)
                    out[key].append(dict(model=key,run=r,group=group,slot=z%2,task=task,document=row["_id"],
                                         length=LENGTH,tokens=code,corpus=CORPUS[1],zip=HASHES["data.zip"]))
                    data[key].append(dict(run=r,group=group,slot=z%2,ids=ids))
                i+=1
                if i==24:
                    break
            assert i==24,(task,i)
    TOKENS.mkdir(parents=True,exist_ok=True)
    for key in KEYS:
        (TOKENS/f"{key}.json").write_text(json.dumps(data[key]))
    return [x for k in KEYS for x in sorted(out[k],key=lambda e:(e["run"],e["group"],e["slot"]))]


def examples(key,r):
    from .warper_design import records
    ids={(v["group"],v["slot"]):v["ids"] for v in json.loads((TOKENS/f"{key}.json").read_text()) if v["run"]==r}
    assert len(ids)==REPS*2
    for t in records(key,r):
        a=ids[int(t["group"]),int(t["slot"])]
        assert len(a)==LENGTH and token_hash(a)==t["tokens"]
    return [[ids[j,slot] for slot in range(2)] for j in range(REPS)]


if __name__=="__main__":
    a=ArgumentParser()
    a.add_argument("--write",action="store_true")
    create=a.parse_args().write
    for path,data in ((HF,list(sources())),(SOURCE,[q for k in KEYS for q in archive(k)]),(DOCS,sample())):
        if create:
            assert not path.exists()
            write_csv(path,data)
        assert read(path)==[{k:str(v) for k,v in q.items()} for q in data]
    verify()
    print("Verified",len(KEYS),"models",len(read(DOCS)),"document prefixes")
