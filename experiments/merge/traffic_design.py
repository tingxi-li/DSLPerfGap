"""Reweight a single historical decode operation using two external length histories.

Azure public traces, CC BY. Patel et al., Splitwise, ISCA 2024. See TRAFFIC.md.
Only the counts of queries at each effective length are used and archived.
"""
from argparse import ArgumentParser
from bisect import bisect_right
from collections import Counter
from functools import lru_cache
from hashlib import sha256
from itertools import accumulate, product
import os
from pathlib import Path
from random import Random
import subprocess

from experiments.pilot.assets import digest
from .backend_design import MODELS, PAGE, corpus, definition, hashed, tokenizer
from .build import HERE
from .design import read
from .stats import write_csv

REV = "77ed9f007086c68a9780a2091a1259523fef508d"
FILES = {
    "code":(8819,237077,"54e9a6d2a4bd06ba1e060304b900abbc74cbea53de96506e60fe5bb4f2277fb6"),
    "conv":(19366,4069299,"2f1e5b666d4e3055fdbba98598ce2ec307767b9064e03e2fa46676dbcc7d0bf8"),
}
BASE = Path(os.environ.get("MERGE_DATA","/tmp/merge_study"))/"trace_lengths"
LENGTHS = HERE/"traffic_lengths.csv"
DOCS = HERE/"traffic_docs.csv"
DRAWS = HERE/"traffic_draws.csv"
MAX_N = 14088
REPLICATES = 13
STRATA = 16
MEASURES = ("step","first","flat")
PR = 3510
ARMS = ("old","aa","new","restore")
BLOCKS = {"local":31,"full":11}
SMALL = (3,4,63,64,65,128,255,256,257,511,512,513,1023,1024,1025,2048,4096,4097,7840,MAX_N)
KINDS = ("local","full")


def archive(k):
    src = f"AzureLLMInferenceTrace_{k}.csv"
    url = f"https://raw.githubusercontent.com/Azure/AzurePublicDataset/{REV}/data/{src}"
    path = BASE/src
    sha = FILES[k][2]
    if not path.exists():
        BASE.mkdir(parents=True,exist_ok=True)
        tmp = path.with_suffix(".part")
        subprocess.run(["curl","-fLsS","--retry","3","-o",tmp,url],check=True)
        assert digest(tmp)==sha
        tmp.replace(path)
    assert digest(path)==sha
    records = read(path)
    assert list(records[0])==["TIMESTAMP","ContextTokens","GeneratedTokens"]
    yield from ((int(q["ContextTokens"]),int(q["GeneratedTokens"])) for q in records)


def histogram(requests):
    # Token one is emitted by the prompt, leaving G-1 one-token forwards.
    diff, first = Counter(), Counter()
    for context, generated in requests:
        assert context>0 and generated>=2
        first[context+1]+=1
        diff[context+1]+=1
        diff[context+generated]-=1
    length, total = {}, 0
    for n in range(min(diff),max(diff)+1):
        total+=diff[n]
        if total:
            assert 0<=first[n]<=total
            length[n] = dict(first=first[n],step=total,flat=1)
    assert total==0
    return length


def extract():
    for k in FILES:
        h = histogram(archive(k))
        for n,x in h.items():
            yield dict(trace=k,n=n,**x)


@lru_cache(None)
def distributions():
    table = {k:{} for k in FILES}
    for x in read(LENGTHS):
        n = int(x["n"])
        z = table[x["trace"]]
        assert n not in z and 2<=n<=MAX_N
        z[n] = row = {k:int(x[k]) for k in MEASURES}
        assert row["step"]>=row["first"]>=0 and row["step"]>0 and row["flat"]==1
    for k,seq in table.items():
        assert sorted(seq)==list(seq)
        assert tuple(sum(x[h] for x in seq.values()) for h in ("first","step"))==FILES[k][:2]
    assert max(max(z) for z in table.values())==MAX_N
    return table


def contexts():
    previous = [t for short in ("mix_decode_inputs","backend_docs","long_docs","score_path_docs")
                for t in read(HERE/(short+".csv"))]
    skip = {x["doc"] for x in previous}
    used = {x["context_sha"] for x in previous}
    prefixes = {v for x in previous for k,v in x.items() if k in ("short","q3_63","qwen_63")}
    toks = {k:tokenizer(k) for k in MODELS}
    run = 0
    for q in corpus():
        uid = q["_id"]
        txt = q["context"]
        h = sha256(txt.encode()).hexdigest()
        if uid in skip or h in used:
            continue
        row = dict(run=run,doc=uid,context_sha=h)
        for k,tok in toks.items():
            seq = tok.encode(txt,add_special_tokens=False).ids
            short = hashed(seq[:63])
            if len(seq)<MAX_N or short in prefixes:
                break
            row[k] = hashed(seq[:MAX_N])
            row[k+"_short"] = short
        else:
            yield row
            used.add(h)
            prefixes.update(row[k+"_short"] for k in toks)
            run+=1
            if run==4:
                return
    raise ValueError(run)


def document(k,r,smoke=False):
    rows = read(DOCS)
    row = rows[3 if smoke else r]
    assert len(rows)==4 and int(row["run"])==(3 if smoke else r)
    return row


def tokens(k,r,smoke=False):
    row = document(k,r,smoke)
    txt, = [q["context"] for q in corpus() if q["_id"]==row["doc"]]
    assert sha256(txt.encode()).hexdigest()==row["context_sha"]
    seq = tokenizer(k).encode(txt,add_special_tokens=False).ids[:MAX_N]
    assert len(seq)==MAX_N and hashed(seq)==row[k]
    return seq


def rank(t, j, u, count=STRATA):
    """j is the quantile stratum, u uniform in 0..t-1. Pooled ranks are exactly uniform."""
    assert t and 0<=j<count and 0<=u<t
    return (j*t+u)//count


def draw(r):
    # Within a workload, sample independently across strata, sets and processes.
    rng = Random(9247100+r*40937)
    for k,z in distributions().items():
        ns = list(z)
        for metric in MEASURES:
            cdf = list(accumulate(x[metric] for x in z.values()))
            total = cdf[-1]
            for s,j in product(range(REPLICATES),range(STRATA)):
                i = rank(total,j,rng.randrange(total))
                idx = bisect_right(cdf,i)
                n = ns[idx]
                assert z[n][metric]>0
                yield dict(run=r,trace=k,measure=metric,rep=s,bin=j,rank=i,total=total,n=n)


def schedules():
    return [v for r in range(3) for v in draw(r)]


def serialized(values):
    return [{k:str(v) for k,v in t.items()} for t in values]


def verify():
    assert serialized(schedules())==read(DRAWS)
    docs = read(DOCS)
    assert len(docs)==4 and [int(z["run"]) for z in docs]==list(range(4))
    for attr in docs[0]:
        assert len({v[attr] for v in docs})==4
    assert set(z["doc"] for z in docs).isdisjoint(
        {z["doc"] for v in ("mix_decode_inputs","backend_docs") for z in read(HERE/f"{v}.csv")})
    support = set.union(*(set(v) for v in distributions().values()))
    assert max(support)==MAX_N
    return sorted(support)


def seed(k,r,phase):
    assert k in MODELS and r in (0,1,2)
    return 6002804+31777*r+373*MODELS.index(k)+250107*KINDS.index(phase)


def order(k,r,phase,smoke=False):
    assert not smoke or r==0
    if smoke:
        values = [dict(n=n) for n in SMALL]
    elif phase=="local":
        values = [dict(n=n) for n in verify()]
    else:
        values = list(draw(r))
    Random(seed(k,r,phase)+1).shuffle(values)
    return values


def params(k):
    d = definition(k)
    assert MAX_N<=d["limit"]
    return dict(model=k,index=-1,pr=PR,active=1,n=MAX_N,q=1,prefix=MAX_N-1,
                dtype="fp16",heads=d["heads"],kv=d["kv"],width=d["width"],
                layers=d["layers"],pages=(MAX_N+PAGE-1)//PAGE+1,mode="decode")


def main(record=False):
    for path,make in ((LENGTHS,extract),(DOCS,contexts),(DRAWS,schedules)):
        data = serialized(make())
        if record:
            assert not path.exists()
            write_csv(path,data)
        assert data==read(path)
    support = verify()
    print("Lengths",len(support),min(support),max(support),"draws per process",len(list(draw(0))))
    for k,z in distributions().items():
        print(k,"step lengths",len(z),"first lengths",sum(bool(x["first"]) for x in z.values()))


if __name__=="__main__":
    cli = ArgumentParser()
    cli.add_argument("--record",action="store_true")
    main(cli.parse_args().record)
