"""Targeted shapes, paired seeds and revisited capacities."""
from random import Random

HITS=((520,128,16),(1000,128,16),(2048,2,16),(3000,48,16),(4096,32,16))
CASES=HITS+((2048,128,16),(2048,512,16),(151936,1,40))
CAPS=(1024,8192)


def seed(run):
    return 618866+run*713527


def cases(run,smoke=False):
    todo=[(j,c) for j in range(len(CASES)) for c in CAPS]
    Random(seed(run)).shuffle(todo)
    for i,(j,c) in enumerate(todo):
        if smoke and (j!=2 or c!=1024):
            continue
        n,m,k=CASES[j]
        order=("old","new") if (j+run+CAPS.index(c))%2==0 else ("new","old")
        for p,side in enumerate(order):
            yield dict(run=run,n=n,m=m,k=k,j=j,chosen=int(j<len(HITS)),cap=c,side=side,
                       seed=seed(run)+100*j,order=i,within=p)


def command(s):
    regex=r"ne=\[%d,%d,1,1\],k=%d,"%(s["n"],s["m"],s["k"])
    return ["perf","-b","CUDA0","-o","TOP_K","--output","sql","-p",regex]
