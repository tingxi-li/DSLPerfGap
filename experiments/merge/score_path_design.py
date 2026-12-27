"""K3b. Real attention widths with natural SDPA and explicit eager paths."""
from collections import Counter
from random import Random

from .design import read
from .score_path_assets import MODELS,DOCUMENTS,TARGET,MAXLEN,definition
from .soft_design import FIRST,NEXT,path

DTYPES=("bf16","fp32")
TEXT={"a":FIRST,"b":NEXT}
MITIGATE={"a":"small","b":"both"}
FULL=tuple(h+"_"+arm for h in TEXT for arm in ("old","aa","first","half","new","restore"))+("stock","default","default_new")
LOCAL=tuple(h+"_"+arm for h in TEXT for arm in ("old","aa","new","restore"))
PHASES=("kernel","operator","full")
BLOCKS={"full":15,"kernel":31,"operator":31}
LIMITS={"fp32":(.001,.005,.0005),"bf16":(.025,.5,.02)}
CONTEXT=(1024,1025,1028,1152)
LONG=(2048,2049,8192,9215,9216,9217)
CROSS=("p70","qwen")


def grid(k):
    tasks=[(n,n,"bf16") for n in CONTEXT]+[(1025,128,"bf16"),(1025,1,"bf16")]
    if k in ("qwen","q3"):
        tasks.extend((n,128,"bf16") for n in LONG)
        tasks.append((9216,1,"bf16"))
    if k in CROSS:
        tasks.append((1025,1025,"fp32"))
    info=definition(k)
    assert len(tasks)==len(set(tasks))
    out=[]
    for idx,(n,q,dtype) in enumerate(tasks):
        assert q<=n<=min(info["limit"],MAXLEN)
        kind="prefill" if n==q else "decode" if q==1 else "chunk"
        out.append(dict(model=k,index=idx,n=n,q=q,prefix=n-q,dtype=dtype,mode=kind,heads=info["heads"],
                        rows=info["heads"]*q,layers=info["layers"],kv=info["kv"],width=info["width"]))
    return out


def seed(k,r):
    return 9231231+3641*MODELS.index(k)+13741*r


def order(k,r):
    group=grid(k)
    Random(seed(k,r)).shuffle(group)
    return group


def request_order(k,r,i):
    o=list(range(TARGET))
    Random(seed(k,r)+123*i+2).shuffle(o)
    return o


def assignment(arm,n):
    if arm=="stock" or arm.startswith("default"):
        return []
    h,variant=arm.split("_")
    count=dict(first=1,half=n//2,old=0,aa=0,new=n,restore=n)[variant]
    op=MITIGATE[h] if variant=="restore" else "new"
    return [(TEXT[h],op if i<count else "old") for i in range(n)]


def location(arm):
    return assignment(arm,1)[0]


def expected(arm,q,full=True):
    n=q["layers"] if full else 1
    return dict(Counter(path(p,a,q["n"],"fp32")[0] for p,a in assignment(arm,n)))


def compare(phase):
    for tag in TEXT:
        tests=("aa","first","half","new","restore") if phase=="full" else ("aa","new","restore")
        for variant in tests:
            yield tag+"_old",tag+"_"+variant
        yield tag+"_new",tag+"_restore"
    if phase=="full":
        yield "default","default_new"
        yield "default","stock"


def documents():
    pairs=read(DOCUMENTS)
    assert len({v["doc"] for v in pairs})==len({v["context_sha"] for v in pairs})==3*TARGET==len(pairs)
    for k in MODELS:
        assert len({v[k+"_short"] for v in pairs})==len(pairs)
        assert min(int(v[k+"_length"]) for v in pairs)>=MAXLEN
    return {(int(v["run"]),int(v["request"])):v for v in pairs}
