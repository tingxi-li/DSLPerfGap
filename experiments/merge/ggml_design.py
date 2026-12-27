"""Nine new PRs and a frozen, separate panel of CUDA row operations in llama.cpp.

Numbers are GGML extents (innermost first). Reconstruct the repository workloads
without depending on its current test suite or copying its test source.
"""
from collections import Counter
from itertools import product
import argparse
from hashlib import sha256

from .build import HERE
from .ggml_frame import CASES, git, revisions
from .design import rank_grid
from .stats import write_csv

# Selected locations in tests/test-backend-ops.cpp in the merged revision.
# A single line for an absent operator is the entry point of the perf suite.
LINES={10441:(3858,3860),15132:(6191,6201),15715:(6414,6414),18343:(8199,8201),
       18362:(8199,8201),18930:(8520,8522),25929:(9678,9678),28713:(12213,12256),
       33137:(17440,17444)}


def case(n,m,y=1,z=1,*,stride=1,k=0,dist="default"):
    return n,m,y,z,stride,k,dist


def test_topk():
    yield case(2,1,k=1)
    for n,m in product((4096,8192,12288,16384,24576,32768,65536,131072),(1,16)):
        yield case(n,m,k=16)
    for k,m in product((1,4,8,10,16,32,40,400),(1,16)):
        for n in (k,1000,65000,200000):
            yield case(n,m,k=k)
    for n,m in product((8192,32768,131072),(1,2,4,8,16,32)):
        yield case(n,m,k=2048)
    for n,m in product((520,1000,2048,3000,4096),(2,16,32,48,64,128,256,512)):
        yield case(n,m,k=16)
    for k in (20,40):
        yield case(151936,1,k=k)
    for n,m,k in product((2,16,128,1024),(1024,8192),(1,2,8,16,32)):
        if k<=n:
            yield case(n,m,k=k)


ARGMAX=[case(n,m) for n,m in ((32,10),(1024,10),(32000,512))]
CUMSUM=[case(128,128,4,4),case(2048,16,5,4),case(20000,10,4,1)]
ARGSORT=[case(n,m) for n,m in ((65000,16),(200000,1),(200000,16))]
# Unfused BF16 RMS_NORM dimensions. Test epsilon can differ.
REPO={10441:ARGMAX,15132:[case(8192,1),case(8192,8192),case(128,8192)],
      18343:CUMSUM,18362:CUMSUM,18930:ARGSORT,28713:list(test_topk()),
      33137:[case(4096,1),case(128,32),case(4096,512),case(128,16384)]}
PUBLIC={10441:ARGMAX,18362:[*CUMSUM,case(152000,10,4)],18930:ARGSORT,
        33137:[case(n,m) for n,m in product((3072,4096),(1,512,2048))]}


def core(pr):
    """One anchor and exactly 16 alternatives, distinct from the supplementary panels."""
    c=case
    if pr==10441:
        return [ARGMAX[0],*[c(n,m) for n,m in product((31,32,33,1023,1024,1025,4096,32000),(1,32))]]
    if pr==15132:
        return [c(4096,10),*[c(n,m) for n,m in product((32,1023,1024,1025),(1,215,216,217))]]
    if pr==15715:
        return [c(4096,1,k=1),*[c(n,m,k=k) for n,m,k in product((128,1023,1024,1025),(1,2048),(0,1))]]
    if pr in (18343,18362):
        # Both historical kernels ignore non-unit column strides. Legal inputs only.
        dev=c(152000,1) if pr==18343 else CUMSUM[0]
        return [dev,*[c(n,m) for n,m in product(
            (128,512,1023,1024,1025,2048,4095,4097),(1,512))]]
    if pr==18930:
        return [ARGSORT[0],*[c(n,m) for n,m in product((1023,1024,1025,2049),(1,2,64,512))]]
    if pr==25929:
        return [c(4096,8192,k=512),*[c(n,8192,k=k,dist=d)
                 for n,k,d in product((1024,1025),(1,127,128,129),("default","constant"))]]
    if pr==28713:
        return [c(151936,1,k=40),*[c(n,m,k=8)
                 for n,m in product((512,513,1024,1025),(1,2,108,109))]]
    if pr==33137:
        return [PUBLIC[pr][0],*[c(n,m) for n,m in product(
                (2047,2048,2049,2052,4092,4095,4097,4100),(1,512))]]
    raise ValueError(pr)


def extra(pr):
    c=case
    if pr in (18343,18362):
        return [c(152000,1),c(152000,10,4),*[c(n,10) for n in (4096,8192,16384,32768,65536)]]
    if pr==15132:
        return [c(n,m) for n,m in product((128,256,4095,4096,4097,8192),(10,215,216,217))]
    if pr==28713:
        return [c(n,m,k=40) for n,m in product((1023,4095,4096,4097,32000,151936),(1,2,4))]
    if pr==15715:
        return [c(n,m,k=k) for n,m,k in product((32,64,512,2048,4096),(1,64,512),(0,1))]
    if pr==25929:
        return [c(n,8192,k=k,dist=d) for n,k,d in product((4096,4097),(31,32,33,512),("default","constant"))]
    return []


def path(pr,n,rows,s,k):
    # Reference strata for the locked SM80 setting, fixed on replication targets.
    if pr==10441:
        return "warp" if n<=32 else "block" if n<=1024 else "loop"
    if pr==15132:
        return "512" if rows<216 else "32" if n<1024 else "128"
    if pr==15715:
        return ("scale" if k else "rms")+("_small" if n<1024 else "_large")
    if pr in (18343,18362):
        assert s==1
        return "short" if pr==18362 and n<1024 else "cub"
    if pr==18930:
        return "bitonic" if n<=1024 else "cub"
    if pr==25929:
        return "vector" if n%4==0 and (n//4+255)//256*k>=128 else "scalar"
    if pr==28713:
        if n<=512 or (1<rows<=108 and n<=1024):
            return "bitonic"
        return "radix" if rows>1 or n>4096 else "cub"
    if pr==33137:
        return ("scalar" if n%4 else "vector512" if n<=2048 else
                "vector512x2" if n<=4096 else "vector1024x4")
    raise ValueError(pr)


def phases(p):
    # A historical DeviceSegmentedSort call can synchronize during launch.
    if p["pr"] in (18930,28713) and p["n"]>1024 and p["rows"]>1:
        return ("direct",)
    return ("direct","graph")


def inputs(pr):
    main=core(pr)
    assert len(set(main))==len(main)==17
    perf=Counter(REPO.get(pr,()))
    prbody=Counter(PUBLIC.get(pr,()))
    extended=list(dict.fromkeys([*main,*perf,*prbody,*extra(pr)]))
    cases=[]
    for j,item in enumerate(extended):
        n,m,y,z,s,k,dist=item
        r=k if pr==25929 else m*y*z
        arm=path(pr,n,r,s,k)
        cases.append(dict(pr=pr,index=j,n=n,m=m,y=y,z=z,stride=s,k=k,dist=dist,
                          core=int(j<len(main)),dev=int(j==0),repo=perf[item],public=prbody[item],
                          rows=r,span=n,width=n,stratum=arm))
    rank_grid(cases[:17])
    assert not any(x["public"] for x in cases[1:17])
    return cases


def sources():
    path="tests/test-backend-ops.cpp"
    for pr,record in revisions().items():
        data=git("show",record["new"]+":"+path)
        a,b=LINES[pr]
        excerpt="\n".join(data.splitlines()[a-1:b])
        if pr in REPO:
            assert "test_"+{"sumrows":"sum_rows","norm":"rms_norm","top-k":"top_k"}.get(
                record["op"],record["op"])+"(" in excerpt
        else:
            assert "make_test_cases_perf" in excerpt
        yield dict(pr=pr,repo=len(REPO.get(pr,())),unique=len(set(REPO.get(pr,()))),
                   public=len(PUBLIC.get(pr,())),total=len(inputs(pr)),
                   url=f"https://github.com/ggml-org/llama.cpp/blob/{record['new']}/{path}#L{a}-L{b}",
                   sha256=sha256(data.encode()).hexdigest(),
                   excerpt_sha256=sha256(excerpt.encode()).hexdigest())


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--generate",action="store_true")
    args=p.parse_args()
    plans=[row for pr in CASES for row in inputs(pr)]
    origins=list(sources())
    if args.generate:
        write_csv(HERE/"ggml_inputs.csv",plans)
        write_csv(HERE/"ggml_origins.csv",origins)
    print(len(plans),len(CASES),sum(len(g) for g in PUBLIC.values()))
