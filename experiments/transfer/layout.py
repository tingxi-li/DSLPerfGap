"""An independent prediction of the launch geometry and instrumented counts."""
from math import prod
import base64
import zlib
import numpy as np

from .design import LANES, SPLIT, pairs, sha


def binding(arm):
    if arm in {"old", "aa", "new", "always"}:
        return dict(old=0,aa=0,new=1,always=2)[arm],0,0
    if arm.startswith("idle"):
        return 3, (8 if arm=="idle1" else 32),int(arm[4:])
    width=int(arm[1:])
    return 3,(32 if arm[0]=="p" else width),width


def expected(t, arm):
    k,m,n,steps=(t[x] for x in ("case","m","extent","length"))
    code,s,w=binding(arm)
    threads=256
    shared=0
    gx=gy=by=1
    needs_zero=False
    if k in LANES:
        if code==3:
            gx=512
        elif k=="goai":
            s,w=32,(1 if code==0 else 32)
            gx,threads=m,32
        else:
            wide=code==2 or (code==1 and not ((k=="scx" and n<=8) or (k=="ggml" and n<32)))
            if k=="locus" and wide:
                threads=128
            w=s=32 if wide else 1
            gx=m*s//threads
    elif k=="ort" and code==0:
        gx=(m+255)//256
        w=s=1
    else:
        if code==0:
            w=s=1
        elif code==1:
            if k=="flash":
                w=s=1 if m>=216 else min(steps,max(216//m,min((steps+1)//2,432//m)))
            elif k=="sgl":
                w=s=steps if m<=256 else 1
            elif k=="ort":
                target=max(32,min(n//16,64),min(108*2048//m,n//4))
                by=min(8,max(1,target//32))
                w=s=min(256,max(1,target//(by*32)))
            elif k=="tona":
                s=w=1 if m>=216 else (2 if m>=108 else 4)
            elif k=="foundry":
                w=s=8
        if k=="sgl":
            threads=128
            gx,gy=m,s
            shared=20480 if code==1 and s==steps else 28672
        elif k=="ort":
            needs_zero=w>1
            threads=32
            if code==3:
                by=8
            gx,gy=s,m
            shared=64
        elif k=="foundry":
            gx,gy=s,m
        else:
            gx=m*s
    return dict(grid=[gx,gy,1],block=[threads,by,1],shared=shared,slot=s,width=w,zero=needs_zero)


def confirm_graph(t, arm, nodes):
    cfg=expected(t,arm)
    ks=[node for node in nodes if node["kind"]==0]
    assert len(ks)==1, (t,arm,nodes)
    node=ks[0]
    assert [node[v] for v in ("block","grid","shared")]==[cfg[v] for v in ("block","grid","shared")], (t,arm,node,cfg)
    assert sorted(v["kind"] for v in nodes)==([0,2] if cfg["zero"] else [0]), (t,arm,nodes)
    name=node["kernel"]
    which={"old":"parent","aa":"parent","new":"landing","always":"landing"}.get(arm,"adapted")
    if t["case"]=="sgl":
        tag="old" if which=="parent" else "new"
        namepart=f"{tag}_{t['extent']}_{0 if which=='adapted' else cfg['width']}"
        assert namepart in name, (t,arm,nodes)
    else:
        assert which in name, (t,arm,nodes)
    return name


def needed(t,a):
    """Native L visits at the primary pair. G and controlled L at every point."""
    return (t["case"] in SPLIT or binding(a)[0]==3 or
            (a in ("old","new","always") and t["index"] in
             (pairs(t["case"])[0]["a"],pairs(t["case"])[0]["b"])))


def size(t,a):
    cfg=expected(t,a)
    return prod(cfg["grid"])*(1+(cfg["block"][0] if t["case"] in LANES else 1))


def payload(t,a):
    """Count executed units (L) or work on thread zero in each CTA (G)."""
    cfg=expected(t,a)
    k=t["case"]
    m,n,l=t["m"],t["extent"],t["length"]
    grid=prod(cfg["grid"])
    threads=prod(cfg["block"])
    s,w=cfg["slot"],cfg["width"]
    if k in LANES:
        i=np.arange(grid*threads,dtype=np.int32)
        rows=(m+grid*threads//s-1-i//s)//(grid*threads//s)
        units=(l+w-1-i%s)//w
        units[i%s>=w]=0
        counts=(rows*units).reshape(grid,threads)
        assert counts.min()>=0 and counts.sum()==m*l
        return counts
    i=np.arange(grid,dtype=np.int64)
    if k=="ort" and a in ("old","aa"):
        counts=np.ones_like(i)
    elif k=="ort":
        rem=n-(i%s)*threads
        stride=4*w*threads
        counts=np.where(i%s<w,(rem+stride-1)//stride,0)
    elif k=="foundry":
        counts=np.where(i%s<w,l//w,0)
    elif k=="sgl":
        counts=np.where(i//m<w,4*l//w,0)
    elif k=="tona":
        counts=np.where(i<m*w,16//w,0)
    elif k=="flash":
        counts=np.where(i<m*w,(l+w-1-i%w)//w,0)
    else:
        raise ValueError(k)
    assert np.count_nonzero(counts)==(grid if k=="ort" and a in ("old","aa") else m*w)
    return counts.reshape(grid,1)


def pack(vec):
    return base64.b64encode(zlib.compress(vec.tobytes(),level=4)).decode("ascii")


def unpack(s):
    return np.frombuffer(zlib.decompress(base64.b64decode(s)),dtype="<i4")


def inspect(t,a,vec):
    assert vec.size==size(t,a)
    exp=payload(t,a)
    ids=vec[:len(exp)]
    actual=vec[len(exp):].reshape(exp.shape)
    positive=(actual>0).any(1)
    assert np.array_equal(actual,exp), (t,a,np.unique(actual),np.unique(exp))
    assert np.array_equal(positive,ids>0) and ids.min()>=0, (t,a,np.unique(ids))
    assert np.unique(ids[positive]).size<=108
    return dict(data_sha=sha(memoryview(vec).cast("B")), blocks=int(positive.sum()),
                sms=len(np.unique(ids[positive])),total=int(actual.sum()),
                hits=int(np.count_nonzero(actual)),possible=actual.size)
