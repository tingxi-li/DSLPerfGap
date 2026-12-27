"""M. Intent proxies and public examples with 16 independent query slots per PR."""
from argparse import ArgumentParser
from dataclasses import dataclass,asdict,replace
from itertools import product
import json
from random import Random

from .build import HERE
from .design import read,rank_grid
from .lm_frame import OPS,FIRST
from .stats import write_csv

GRID=HERE/"lm_grid.csv"
PHASES=("graph","direct")
ARMS=("old","aa","new")
BLOCKS=31
SM=108
PANEL={"rms":"source timer","sample":"one-hot fixture","decode":"decode fixture",
       "prefill":"prefill fixture","fill":"quantization fixture","expert":"routing dimensions"}


@dataclass(frozen=True)
class Case:
    q:tuple
    dim:int
    dtype:str="fp16"
    h:int=1
    kv:int=1
    dv:int=0
    prefix:tuple=()
    layout:str="dense"
    values:str="normal"
    page:int=0
    bits:int=0
    residual:int=0
    causal:int=1

    def params(self):
        return json.dumps(asdict(self),sort_keys=True,separators=(",",":"))


def restore(t):
    v=json.loads(t["params"])
    return Case(**{k:tuple(x) if k in ("q","prefix") else x for k,x in v.items()})


def rms(n,d,h=1,layout="dense",dtype="fp16",res=0):
    return Case((n,),d,dtype,h,layout=layout,residual=res)


def route(n,e=64,k=6,form="uniform"):
    return Case((n,),e,"int64",k,values=form)


def sample(n,v,form="flat",dtype="fp32"):
    return Case((n,),v,dtype,values=form)


def flash(n,d=128,h=8,k=2,lay="hsd",causal=1,past=0):
    return Case((n,),d,h=h,kv=k,dv=d,prefix=(past,),layout=lay,causal=causal)


def paged(b,n,h=16,k=8,d=128,lay="bshd",page=16):
    return Case((1,)*b,d,h=h,kv=k,dv=d,prefix=(n-1,)*b,layout=lay,page=page)


def fill(b,n,h=8,d=128,t=8,past=15,lay="bshd",page=16):
    return Case((n,)*b,d,"fp32",h,h,prefix=(past,)*b,layout=lay,page=page,bits=t,values="integer")


# Synthetic targets. Only #3814's shape also occurs in a public timing script.
TARGETS={3356:route(4096),3465:flash(4096),3510:paged(1,32768),
         3814:rms(992,128),4056:sample(64,32768,"front"),4140:fill(1,4096,past=0),
         4153:rms(4096,128,16,"query","bf16"),4529:route(4096,256,8)}


def examples(p):
    op=OPS[p]
    if op=="expert":
        return [route(n) for n in (256,128)]
    if op=="rms":
        return [rms(8128,5120),rms(8128,5120,dtype="fp32"),rms(992,128),rms(65537,128,dtype="fp32")]
    if op=="sample":
        return [sample(b,n,"fixture",dt) for b,n in ((60,8),(2,2000)) for dt in ("fp32","fp16","bf16")]
    if op=="fill":
        return [Case(z,32,"fp32",4,4,prefix=(1,16,31,24),layout="bshd",page=16,bits=t,values="integer")
                for z,t in product(((1,1,1,1),(1,8,16,24)),(8,4))]
    if op=="prefill":
        return [Case((30,50,70,90),d,h=h,kv=2,dv=32,prefix=(50,40,30,20),layout="hsd",values="random",causal=c)
                for d,h,c in product((32,48),(8,2),(1,0))]
    if op=="decode":
        return [Case((1,)*4,d,h=h,kv=2,dv=32,prefix=(50,40,30,20),layout=l,values="random",page=16)
                for d,h,l in product((48,32),(128,8,2),("bshd","bhsd"))]
    raise KeyError(p)


def queries(p):
    op=OPS[p]
    if op=="expert":
        return [route(n,e,k,f) for n,e,k,f in (
            (1,64,6,"uniform"),(8,256,8,"uniform"),(32,32,2,"uniform"),(32,128,4,"hot"),
            (127,64,6,"uniform"),(129,64,6,"uniform"),(256,64,6,"hot"),(511,128,4,"uniform"),
            (512,128,4,"uniform"),(513,128,4,"uniform"),(1024,256,8,"uniform"),(1024,256,8,"hot"),
            (2048,64,6,"uniform"),(4096,256,8,"cyclic"),(8192,256,8,"uniform"),(16384,64,6,"uniform"))]
    if op=="rms":
        return [rms(1,128),rms(8,128),rms(32,127),rms(32,129),rms(128,256),rms(768,512),
                rms(1024,1024),rms(2048,2048),rms(3455,128),rms(3456,128),rms(3457,128),
                rms(4096,4096,res=1),rms(128,128,16,"query","bf16"),rms(128,128,8,"key","bf16"),
                rms(4096,128,16,"dense","bf16"),rms(4096,128,8,"key","bf16")]
    if op=="sample":
        return [sample(n,v,f) for n,v,f in (
            (1,8,"flat"),(1,127,"flat"),(1,128,"flat"),(1,129,"flat"),
            (7,256,"flat"),(8,256,"flat"),(9,256,"flat"),(16,1024,"front"),
            (64,1024,"flat"),(64,1024,"front"),(64,8192,"flat"),(64,8192,"tail"),
            (256,4096,"front"),(256,4096,"flat"),(512,32768,"flat"),(512,32768,"front"))]
    if op=="prefill":
        return [flash(n) for n in (1,63,64,65,127,128,129,255,256,257,1024)]+[
            flash(128,64),flash(512,64,8,8),flash(1024,lay="shd"),flash(2048,causal=0),
            flash(128,past=8192)]
    if op=="decode":
        return [paged(1,n) for n in (16,63,64,65,255,256,257,2048,8192)]+[
            paged(2,2048),paged(3,2048),paged(4,2048),paged(5,2048),paged(16,2048),
            paged(32,256,k=2),paged(64,32,lay="bhsd")]
    if op=="fill":
        return [fill(1,n) for n in (1,2,15,16,17,31,32,33,255,256,257)]+[
            fill(32,1),fill(64,1,t=4),fill(8,16,t=4),fill(8,256,t=4),fill(1,4096,t=4)]
    raise KeyError(p)


def controls(p):
    op=OPS[p]
    if op=="expert":
        for e,n,f in product((32,64,128,256,512),(1,32,128,1024,4096),("uniform","hot","cyclic")):
            yield "traffic",route(n,e,8,f)
        for e in (63,64,65,127,128,129,255,256,257):
            yield "experts",route(1024,e,8)
        for n in (127,128,129,255,256,257,511,512,513,1023,1024,1025):
            yield "tokens",route(n,64,6)
    if op=="rms":
        for n,w in product((32,1024,4096),(63,64,65,127,128,129,255,256,257,512,1024,2048,2049,4096)):
            yield "width",rms(n,w)
        for n,w in product((1727,1728,1729,3455,3456,3457,6912,6913,13824,13825),
                           (128,256,512,4096)):
            yield "grid",rms(n,w)
        for n,h,dt in product((1,32,256,1024,4096),(8,16),("bf16","fp16")):
            for l in ("dense","key" if h==8 else "query"):
                yield "stride",rms(n,128,h,l,dt)
        for n,w,on in product((1,32,4096),(128,1024,2048,4096),(0,1)):
            yield "residual",rms(n,w,res=on)
    if op=="sample":
        for b,n,f in product((1,8,64,256),(128,256,1024,8192,32768),("front","tail","flat")):
            yield "distribution",sample(b,n,f)
        for b,n in product((7,8,9,63,64,65),(127,128,129,255,256,257)):
            yield "tile",sample(b,n)
    if op=="prefill":
        for n,d,l,c in product((64,127,128,129,512,1024),(64,128),("hsd","shd"),(0,1)):
            yield "packed",flash(n,d,lay=l,causal=c)
        for d,n,past in product((64,128),(1,128),(0,127,128,129,1024,8192)):
            yield "prefix",flash(n,d,past=past)
        for d in (32,64,128,256):
            for n in (64,1024):
                yield "dimension",flash(n,d)
    if op=="decode":
        for b,n in product((1,2,3,4,5,8,9,16,17,32,33,64),(32,512,2048,8192)):
            yield "split",paged(b,n)
        for b,n,l,k in product((1,4,16),(128,4096),("bshd","bhsd"),(2,8,16)):
            yield "layout",paged(b,n,k=k,lay=l)
        for t in (15,16,17,1023,1024,1025,4095,4096,4097,16384):
            yield "length",paged(1,t)
    if op=="fill":
        for b,n,l,t in product((1,8,64),(1,2,16,128),("bshd","bhsd"),(4,8)):
            yield "layout",fill(b,n,lay=l,t=t)
        for n,past,heads in product((1,2,15,16,17,1024),(0,1,15,16,17),(2,8)):
            yield "prefix",fill(1,n,past=past,h=heads)
        for t in (4,8):
            for x in ((1,1,1,128),(1,1,1,1),(128,128,128,128)):
                yield "mixed",replace(fill(4,1,t=t),q=x)


def cdiv(n,k):
    return (n+k-1)//k


def power(n):
    return 1<<(n-1).bit_length()


def parts(x):
    groups=x.h//x.kv
    blocks=cdiv(x.h,min(max(16,min(x.page,power(groups))),groups))
    work=cdiv(SM*8//blocks,power(len(x.q)))
    return blocks,max(4,min(64,1<<(work.bit_length()-1)))


def rms_plan(p,x,after):
    n=sum(x.q)*x.h
    if p==3814 and not after:
        return n,4,2
    latest=p==4153 and after
    warps=min(cdiv(power(x.dim),2048 if latest else 128),4)
    limit=SM*min(32,64//warps)
    stages=1 if latest else min(5,cdiv(n,limit))
    return min(n,limit),warps,stages


def axes(p,x):
    op=OPS[p]
    n=sum(x.q)
    nk=n+sum(x.prefix)
    length=max((i+j for i,j in zip(x.q,x.prefix)),default=max(x.q))
    if op=="expert":
        return n,x.h,x.dim,"assignments",str(min(256,power(x.dim)))+"-"+str(power(x.h))
    if op=="rms":
        a,b=[rms_plan(p,x,t) for t in (False,True)]
        cat=("copy" if x.layout!="dense" and n>1 else "direct")+str(x.residual)
        return n*x.h,x.dim,x.dim,"elements",cat+"-"+str(a[1:])+"-"+str(b[1:])
    if op=="sample":
        return n,x.dim,x.dim,"scores","one" if x.dim<=128 else "loop"
    if op=="prefill":
        return nk,x.h*x.dim,length,"key positions times query head elements",str(power(x.dim))+"-"+str(x.causal)
    if op=="decode":
        return nk,x.kv*x.dim,length,"key elements","split"+str(parts(x)[1])+"-"+x.layout
    if op=="fill":
        return n,x.h*x.dim,max(x.q),"key elements",str(x.bits)+("-decode" if max(x.q)==1 else "-prefill")
    raise KeyError(p)


def grid(p):
    panel=examples(p)
    intent=TARGETS[p]
    held=queries(p)
    assert len(panel)==len(set(panel)) and len(held)==len(set(held))==16
    assert not set(held).intersection(panel+[intent])
    menu={intent:"anchor",**dict.fromkeys(held,"query")}
    for x in panel:
        menu.setdefault(x,"fixture")
    for tag,x in controls(p):
        menu.setdefault(x,tag)
    group=[]
    for i,(x,stage) in enumerate(menu.items()):
        assert min(x.q)>0
        if x.prefix:
            assert len(x.prefix)==len(x.q)
        rows,span,w,unit,st=axes(p,x)
        a=dict(pr=p,op=OPS[p],index=i,stage=stage,dev=int(i==0),core=int(i<=16),panel=int(x in panel),
               source=PANEL[OPS[p]] if x in panel else "proxy" if not i else "design",
               dtype=x.dtype,layout=x.layout,values=x.values,h=x.h,kv=x.kv,d=x.dim,page=x.page,bits=x.bits,
               causal=x.causal,residual=x.residual,b=len(x.q),n=sum(x.q),qmax=max(x.q),
               past=sum(x.prefix),params=x.params(),rows=rows,span=span,size=rows*span,width=w,
               unit=unit,stratum=st)
        assert restore(a)==x
        group.append(a)
    rank_grid(group[:17])
    return group


def seed(p,r):
    return 1177141+p*127+r*908131


def draw(q,r):
    # Hold the random stream fixed across a pair of related PRs, both layouts
    # of an operation, content manipulations and neighbouring inputs.
    return seed(FIRST.get(q["op"],q["pr"]),r)+123123123


def sequence(p,r):
    start,*rest=grid(p)
    Random(seed(p,r)).shuffle(rest)
    return [start,*rest]


def verify(write=False):
    rows=[z for p in OPS for z in grid(p)]
    if write:
        write_csv(GRID,rows)
    for q,t in zip(rows,read(GRID),strict=True):
        assert {k:str(q.get(k,"")) for k in t}==t and set(q)<=set(t)
    return rows


if __name__=="__main__":
    cli=ArgumentParser()
    cli.add_argument("--record",action="store_true")
    cases=verify(cli.parse_args().record)
    for p in OPS:
        q=[x for x in cases if x["pr"]==p]
        print(p,len(q),sum(x["panel"] for x in q))
    print("All",len(cases),sum(x["panel"] for x in cases))
