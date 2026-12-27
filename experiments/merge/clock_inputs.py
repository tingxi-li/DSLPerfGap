"""Choose shared 2WikiMQA documents. Never write text or token IDs."""
from hashlib import sha256
import json
import random
from zipfile import ZipFile

from .clock_design import COUNT,N,INPUTS,TASK
from .design import read
from .stats import write_csv


def tokenize(model):
    from tokenizers import Tokenizer
    from experiments.pilot.assets import MODELS,model_path
    from .models import directory
    root=model_path(model) if model in MODELS else directory(model)
    tk=Tokenizer.from_file(str(root/"tokenizer.json"))
    return lambda s: tk.encode(s,add_special_tokens=False).ids


def texts():
    from experiments.pilot.assets import HASHES,digest,DATA
    src=DATA/"LongBench/data.zip"
    assert digest(src)==HASHES["data.zip"]
    with ZipFile(src) as f:
        return {v["_id"]:v["context"] for v in map(json.loads,f.open(f"data/{TASK}.jsonl"))}


def design():
    text=texts()
    order=sorted(text)
    random.Random(39900652).shuffle(order)
    funcs={m:tokenize(m) for m in COUNT}
    seen=set()
    j=0
    for k in order:
        s=text[k]
        prefix=s[:8000]
        if prefix in seen:
            continue
        seen.add(prefix)
        sizes={m:len(t(s)) for m,t in funcs.items()}
        if min(sizes.values())>=17*129:
            yield dict(run=j//N,request=j%N,doc=k,sha256=sha256(s.encode()).hexdigest(),**sizes)
            j+=1
        if j==3*N+1:
            break
    assert j==3*N+1


def cells(run):
    a=[r for r in read(INPUTS) if int(r["run"])==run]
    assert [int(r["request"]) for r in a]==list(range(1 if run==3 else N))
    return a


def requests(model,run):
    import torch
    docs=texts()
    tk=tokenize(model)
    buf=[]
    for a in cells(run):
        s=docs[a["doc"]]
        assert sha256(s.encode()).hexdigest()==a["sha256"]
        t=tk(s)
        assert len(t)==int(a[model])>=17*129
        buf.append(torch.tensor(t[:17*129],dtype=torch.int64).view(17,129))
    return buf


def batch(buf,h):
    # The 17th window is separate. Use the first h 129-token segments for decode.
    return [v[16:, :128].contiguous() if h==128 else v[:h] for v in buf]


if __name__=="__main__":
    d=list(design())
    if INPUTS.exists():
        assert [{k:str(v) for k,v in i.items()} for i in d]==read(INPUTS)
    else:
        write_csv(INPUTS,d)
    print(len(d),"documents")
