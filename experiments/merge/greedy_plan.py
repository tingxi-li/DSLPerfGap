"""Test how one greedy selection propagates from logits to a complete forward."""
from random import Random
from .warper_design import KEYS, VOCAB, LENGTH, records

PR=1676
BATCH=(1,4,16)
PREFIX=(0,511)
SECTIONS=("synthetic","cold","repeat","split","full")
PHASES=("synthetic","cold","repeat","tail","producer","split","full")
ARMS=("old","aa","new")
MODEL=("producer","split","full")
MARGINS=(.5,1,2,5)


def seed(key,r):
    return 70918476+10007*KEYS.index(key)+1931*r


def mode(prefix):
    assert prefix in PREFIX
    return "decode" if prefix else "prefill"


def selections(key,r):
    # Rotate among document tasks before subsampling and share IDs across models.
    group=records(key,r)
    assert len(group)==18
    values=sorted(group,key=lambda x:(int(x["group"])%3,int(x["slot"]),(int(x["group"])//3-r)%3))
    return [(int(x["group"]),int(x["slot"])) for x in values]


def documents(key,r,n):
    actual={(int(x["group"]),int(x["slot"])):x for x in records(key,r)}
    return [actual[pair] for pair in selections(key,r)[:n]]


def plan(key,r):
    cases=[dict(model=key,context=mode(prefix),batch=n,vocab=VOCAB[key],prompt=LENGTH,prefix=prefix)
           for prefix in PREFIX for n in BATCH]
    Random(seed(key,r)).shuffle(cases)
    return cases


def synthetic(key,r,n):
    return seed(key,r)+103771*n


def status(lo,hi,stable,margin=1):
    if not stable:
        return "unstable"
    if margin is None:
        if lo>1.20:
            return "loss"
        if hi<1/1.10:
            return "gain"
        return "unresolved"
    band=margin/100
    if hi<1-band:
        return "gain"
    if lo>1+band:
        return "loss"
    if lo>1-band and hi<1+band:
        return "bounded"
    return "unresolved"


def forecast(full,cold,tail,published):
    """Only pass-zero old full latency and selector clocks are available."""
    t=full["old_before"]
    assert t>0 and published>0
    return dict(unchanged=0.,relative=100*(cold["old_ratio"]-1),
                published=100*cold["old_before"]*(1/published-1)/t,
                cold=100*cold["old_delta"]/t,tail=100*tail["old_delta"]/t)
