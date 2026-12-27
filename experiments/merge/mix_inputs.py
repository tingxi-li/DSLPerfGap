"""Save only document keys, window positions and input digests. No weights or text."""
from argparse import ArgumentParser
from hashlib import sha256
from random import Random
import json

from .mix_design import AXIS,B,DATA,MODELS,PRED,PR,SETS,TAGS,VALUES,validate
from .build import RESULTS
from .design import read
from .stats import write_csv


def images():
    frame=list(range(3925))
    Random(41129).shuffle(frame)
    keys=frame[352:1152]+frame[1728:2920]
    Random(75317).shuffle(keys)
    width=SETS*B*16
    assert len(keys)>=3*width
    for r in range(3):
        for i,item in enumerate(keys[r*width:(r+1)*width]):
            yield r,i//16,i%16,str(item),0,None


def digest(values):
    return sha256(json.dumps(values,separators=(",",":")).encode("ascii")).hexdigest()


def texts(model,r):
    from experiments.pilot.assets import HASHES,DATA as SOURCE,model_path,digest as file_hash
    from tokenizers import Tokenizer
    from zipfile import ZipFile
    z=SOURCE/"LongBench/data.zip"
    assert file_hash(z)==HASHES["data.zip"]
    tok=Tokenizer.from_file(str(model_path(model)/"tokenizer.json"))
    corpus="gov_report" if model=="qwen" else "multi_news"
    with ZipFile(z) as f:
        v=sorted(map(json.loads,f.open("data/"+corpus+".jsonl")),key=lambda d:d["_id"])
    assert len({row["_id"] for row in v})==len(v)
    if model=="tiny":
        # Same eligibility as the earlier TinyLlama experiment, other documents.
        ids=tok.encode_batch([d["context"] for d in v],add_special_tokens=False)
        ok=[(d["_id"],w.ids[:2048]) for d,w in zip(v,ids) if len(w.ids)>=2048]
        avoid={32+8*f+i for f in range(3) for i in range(6)}
        take=[p for j,p in enumerate(ok) if j not in avoid]
        Random(551227).shuffle(take)
        width=SETS*B
        assert len(take)>=width*3
        for j,(uid,t) in enumerate(take[width*r:width*(r+1)]):
            yield r,j,0,uid,0,t
    else:
        assert model=="qwen"
        # Retain the original fold partition but begin after all 6 x 128 windows.
        Random(45763).shuffle(v)
        available=[]
        for d in v[r::3]:
            toks=tok.encode(d["context"],add_special_tokens=False).ids
            for start in range(0,len(toks)-128,129):
                available.append((d["_id"],start,toks[start:start+129]))
        Random(87104+r).shuffle(available)
        size=SETS*B*16
        assert len(available)>=768+size
        for i,(uid,start,seq) in enumerate(available[768:768+size]):
            yield r,i//16,i%16,uid,start,seq


def manifest(model,r):
    cases=images() if model=="resnet" else texts(model,r)
    for fold,j,i,source,start,values in cases:
        if r==fold:
            row=dict(model=model,run=r,group=j//B,slot=j%B,i=i,source=source,start=start,
                     sha=digest(values if values is not None else ["image_id",source]))
            yield row,values


def anchors(folder):
    table=read(folder/"model_baselines.csv")
    for model in MODELS:
        tests={k:v for k,v in TAGS[model].items()}
        for endpoint,val in enumerate(VALUES[model]):
            rules=dict(**tests,model=model,pr=str(PR[model]),primary="1",**{AXIS[model]:str(val)})
            t,=[t for t in table if all(t[k]==v for k,v in rules.items())]
            assert t["both_material"]==("slower" if endpoint else "faster")
            yield dict(model=model,pr=t["pr"],axis=AXIS[model],endpoint=endpoint,value=val,
                       **{k:t[k] for k in ("study","old_us","delta","ratio","lower","upper","both_material")})


def main(write):
    sample=[v for m in MODELS for r in range(3) for v,_ in manifest(m,r)]
    old=list(anchors(RESULTS/"tables"))
    for path,t in ((DATA,sample),(PRED,old)):
        if write:
            write_csv(path,t)
        assert read(path)==[{k:str(v) for k,v in row.items()} for row in t]
    print("Distinct inputs",validate(),"endpoints",len(old))


if __name__=="__main__":
    cli=ArgumentParser()
    cli.add_argument("--write",action="store_true")
    main(cli.parse_args().write)
