"""U2. Fixed decoding history lengths, fresh VCSum contexts and first-process forecast."""
from argparse import ArgumentParser
from hashlib import sha256

from . import mix_design as design
from .backend_design import corpus,documents,grid,hashed,tokenizer
from .build import HERE,RESULTS
from .design import read
from .stats import write_csv

MODELS=("q3",)
PR={"q3":3510}
AXIS={"q3":"length"}
VALUES={"q3":(4096,65)}
GRID=[next(t for t in grid("q3") if (t["pr"],t["n"],t["q"])==(3510,n,1)) for n in VALUES["q3"]]
DATA=HERE/"mix_decode_inputs.csv"
PRED=HERE/"mix_decode_forecasts.csv"


def seed(m,r):
    assert m=="q3"
    return design.seed("tiny",r+3)


def order(m,r):
    assert m=="q3"
    return design.order("tiny",r+3)


def trials(m,r,g):
    assert m=="q3"
    return design.trials("tiny",r+3,g)


def candidates():
    source=documents()
    reserved={v["doc"] for v in source}
    used={v["context_sha"] for v in source}
    prefixes={v["q3_63"] for v in source}
    tok=tokenizer("q3")
    i=0
    for item in corpus():
        key=item["_id"]
        context=item["context"]
        sha=sha256(context.encode()).hexdigest()
        if key in reserved or sha in used:
            continue
        tokens=tok.encode(context,add_special_tokens=False).ids
        short=hashed(tokens[:63])
        if len(tokens)<4096 or short in prefixes:
            continue
        yield dict(run=i%3,group=i//(3*design.B),slot=(i//3)%design.B,doc=key,
                   context_sha=sha,short=short,n65=hashed(tokens[:65]),n4096=hashed(tokens[:4096]),
                   length=len(tokens))
        used.add(sha)
        prefixes.add(short)
        i+=1
        if i==3*design.SETS*design.B:
            return
    raise ValueError(i)


def validate():
    rows=read(DATA)
    previous=documents()
    assert len(rows)==3*design.SETS*design.B==96
    for field in ("doc","context_sha","short","n65","n4096"):
        assert len({x[field] for x in rows})==len(rows)
    for field,name in (("short","q3_63"),("doc","doc"),("context_sha","context_sha")):
        assert not {x[field] for x in rows}&{x[name] for x in previous}
    for i,v in enumerate(rows):
        assert (i%3,i//24,i//3%8)==tuple(int(v[k]) for k in ("run","group","slot"))
        assert int(v["length"])>=4096
    return rows


def inputs(r):
    tok=tokenizer("q3")
    z={x["_id"]:x["context"] for x in corpus()}
    samples=[]
    for t in validate():
        if int(t["run"])!=r:
            continue
        x=z[t["doc"]]
        assert sha256(x.encode()).hexdigest()==t["context_sha"]
        tokens=tok.encode(x,add_special_tokens=False).ids
        assert len(tokens)==int(t["length"]) and hashed(tokens[:63])==t["short"]
        assert all(hashed(tokens[:n])==t["n"+str(n)] for n in VALUES["q3"])
        samples.append(tokens[:4096])
    return samples


def prior(root=RESULTS):
    from .backend_report import parse,collect
    _,_,_,record=parse(root/"backend/q3-0.jsonl.gz","q3",0)
    for j,q in enumerate(GRID):
        c=collect(q,[v for v in record if (v["index"],v["phase"],v["base"],v["arm"])==
                     (q["index"],"full","old","new")])
        assert c["valid"] and c["stable"]
        assert c["ratio_lo"]>1.01 if j else c["ratio_hi"]<.99
        yield dict(model=q["model"],pr=q["pr"],axis="length",endpoint=j,value=q["n"],study="backend",
                   run=0,**{k:c[k] for k in ("old_us","delta","ratio","ratio_lo","ratio_hi","aa")})


if __name__=="__main__":
    cli=ArgumentParser()
    cli.add_argument("--record",action="store_true")
    write=cli.parse_args().record
    for dest,rows in ((DATA,list(candidates())),(PRED,list(prior()))):
        if write:
            write_csv(dest,rows)
        assert read(dest)==[{k:str(v) for k,v in t.items()} for t in rows]
    print("Context count",len(validate()))
