"""L. Pre-timing workload grid. One author menu and 16 held tests per change."""
from argparse import ArgumentParser
from math import prod
from random import Random

from .build import HERE
from .design import rank_grid,read
from .lanes_evidence import DOCUMENTED,EVIDENCE,EXAMPLES,PUBLIC,Work,restore
from .lanes_extract import SELECT
from .stats import write_csv

GRID=HERE/"lanes_grid.csv"
ARMS=("old","aa","new")
PHASES=("direct","graph")
ITEMSIZE={"fp16":2,"bf16":2,"fp32":4,"fp64":8,"i8":1,"i64":8}
OFF={"aligned":0,"dense":0,"x1":1,"x4":4,"x8":8}


def published(p):
    examples={}
    for x in read(EXAMPLES):
        if int(x["pr"])==p:
            key=restore(x)
            examples.setdefault(key,[]).append(int(x["ordinal"]))
    return examples


def rpt(n,total,form="equal"):
    return Work((n,),(total,),"i64",form)


def triangle(b,h,w,t,ip,upper=1,k=0):
    return Work((b,h,w),(upper,k,ip),t)


def depth(h,kh,kw=None,stride=1,pad=0,dilation=1,dtype="fp32"):
    return Work((8,64,h,h),(kh,kh if kw is None else kw,stride,pad,dilation),dtype,"ternary")


def index(n,w,layout="aligned",values="uniform",d="fp16",op="select",rows=8192):
    return Work((rows,w),(n,64 if op=="select" else 0),d,values,layout)


def held(p):
    op=SELECT[p]
    if op=="repeat":
        return [rpt(n,2**20,form) for n in (32,32768,524288,2**20) for form in ("equal","front")]+[
            rpt(n,n*k) for n in (4096,65536) for k in (1,31,32,33)]
    if op=="histc":
        return [Work((2**20,),(bins,),values=v) for bins in (99,100,101,999,1000,1001,12285,12286)
                for v in ("wide","narrow")]
    if op=="cumsum":
        return [Work((m,n),values="sign") for m in (32,32768)
                for n in (1,31,32,33,255,256,257,1024)]
    if op=="triangle":
        return [triangle(256,128,n,t,ip) for t in ("fp16","fp32")
                for n in (1,127,128,129) for ip in (0,1)]
    if op=="depthwise":
        return [depth(h,k,dtype="fp16" if h==56 else "fp32")
                for h in (56,113) for k in (1,2,3,4,5,6,7,9)]
    if op=="select":
        return [index(n,1024) for n in (15,16,17,32)]+[
            index(8192,w,layout) for w in (127,128,129,1023,1024,1025)
            for layout in ("aligned","x1")]
    assert op=="gather"
    return [index(16384,w,layout,op=op) for w in (8,15,16,17,128,255,256,257)
            for layout in ("aligned","dense")]


def controls(p):
    op=SELECT[p]
    if op=="repeat":
        for n in (16,256,4096,32768,262144,1048576):
            for form in ("equal","front","zipf","stripes"):
                yield "load",rpt(n,2**20,form)
        for k in (1,2,4,8,16,31,32,33,64):
            for n in (4096,131072):
                yield "repeats",rpt(n,n*k)
    elif op=="histc":
        for n in (4096,2**20,2**23):
            for bins in (80,100,500,1000,2048,12285,12286,12287):
                for v in ("wide","narrow","spike"):
                    yield "content",Work((n,),(bins,),values=v)
    elif op=="cumsum":
        for m in (31,32,33,16384):
            for n in (2,31,32,33,63,64,65,1023,1024,1025):
                yield "tile",Work((m,n),values="sign")
    elif op=="triangle":
        for n in (1,2,3,4,5,8,16,32,64,128,129):
            for t in ("i8","fp16","fp32","fp64"):
                for ip in (0,1):
                    yield "padding",triangle(4096,32,n,t,ip)
        for ip in (0,1):
            for upper in (0,1):
                for k in (-768,0,768):
                    yield "diagonal",triangle(4,1024,1024,"fp16",ip,upper,k)
    elif op=="depthwise":
        for k in (2,3,4,5,6,7):
            for stride,pad,dil in ((1,0,1),(2,0,1),(1,k//2,1),(1,k-1,2)):
                for kw in (1,k):
                    yield "filter",depth(64,k,kw,stride,pad,dil,"fp16")
    elif op in ("gather","select"):
        if op=="gather":
            yield "correctness",Work((16,2,16),(1,1))
        for t in ("fp16","bf16","fp32"):
            for n,w in ((32768,8),(16384,128),(2048,1024),(2048,1025)):
                for values in ("uniform","sorted","one"):
                    layouts=("aligned","x1","x4","x8")+ (("dense",) if op=="gather" else ())
                    for layout in layouts:
                        yield "address",index(n,w,layout,values,t,op)
        if op=="select":
            for d in ("bf16","fp16"):
                for j in (64,32):
                    for layout in ("aligned","x1","x4"):
                        yield "script",Work((24,192,156),(0,j),d,"script",layout)


def route(p,x,new):
    op=SELECT[p]
    if op=="repeat":
        return "warp" if new else "thread"
    if op=="histc":
        bins,=x.params
        if new:
            return "shared" if bins*4+8<49152 else "global"
        return "shared" if bins<100 else ("multi" if bins<1000 else "global")
    if op=="cumsum":
        return "sklansky" if new else "brent"
    if op=="triangle":
        if not new:
            return "single"
        return "pack%d%s"%(8//ITEMSIZE[x.dtype],"ip" if x.params[2] else "out")
    if op=="depthwise":
        kh,kw=x.params[:2]
        if kh==kw and (kh in (1,3) or (new and kh==5)):
            return "fixed%d"%kh
        return "bounds" if new else "generic"
    n,mode=x.params
    stride=prod(x.shape[1:])*ITEMSIZE[x.dtype]
    addr=OFF[x.layout]*ITEMSIZE[x.dtype]
    if op=="select":
        if n and n<=16:
            return "small"
        if not new or ITEMSIZE[x.dtype]!=2:
            return "scalar"
        if addr%8 and not stride%8:
            return "fallback"
        return "mixed" if stride%8 else "pack4"
    assert op=="gather"
    return ("vec16" if new and mode==0 and x.layout!="dense" and
            n>1 and stride%16==0 and addr%16==0 else "iterator")


def output(p,x,nscript=0):
    op=SELECT[p]
    if op in ("repeat","histc"):
        return x.params
    if op=="depthwise":
        kh,kw,s,pad,dil=x.params
        b,c,h,w=x.shape
        return (b,c,(h+2*pad-dil*(kh-1)-1)//s+1,(w+2*pad-dil*(kw-1)-1)//s+1)
    if op=="select":
        return (x.params[0] or nscript,*x.shape[1:])
    if op=="gather":
        shape=list(x.shape)
        n,dim=x.params
        shape[dim]=n
        return tuple(shape)
    return x.shape


def axes(p,x):
    op=SELECT[p]
    shape=output(p,x)
    if op=="repeat":
        return x.shape[0],1,max(1,x.params[0]//x.shape[0]),"source"
    if op=="histc":
        return x.shape[0],1,x.params[0],"source"
    if op=="depthwise":
        return prod(shape[:-1]),shape[-1],max(x.params[:2]),"output"
    if op in ("gather","select"):
        return ((shape[0] or x.shape[0]),prod(shape[1:]),prod(shape[1:]),
                "output" if shape[0] else "source")
    return prod(shape[:-1]),shape[-1],shape[-1],"output"


def grid(pr):
    panel=published(pr)
    dev=next(iter(panel))
    queries=held(pr)
    assert len(queries)==len(set(queries))==16 and not set(queries).intersection(panel)
    items={dev:"anchor",**dict.fromkeys(queries,"query")}
    for x in panel:
        items.setdefault(x,"panel")
    for stage,x in controls(pr):
        items.setdefault(x,stage)
    result=[]
    sources={}
    for j,(x,stage) in enumerate(items.items()):
        ids=panel.get(x,[])
        assert x.layout in OFF
        assert prod(x.shape)<2**31 and prod(output(pr,x,24*1599))<2**31
        rows,span,width,unit=axes(pr,x)
        # Share draws across address and distribution contrasts.
        key=(x.shape,x.params,x.dtype)
        src=sources.setdefault(key,len(sources))
        old,new=(route(pr,x,k) for k in (False,True))
        if SELECT[pr]=="select" and new not in ("scalar","small"):
            assert prod(output(pr,x,1))%128==0
        z=dict(pr=pr,op=SELECT[pr],index=j,stage=stage,core=int(j<=16),dev=int(j==0),
               panel=int(bool(ids)),public=int(bool(ids) and pr in PUBLIC),
               documented=int(bool(ids) and pr in DOCUMENTED),occurrences=len(ids),
               ordinal=" ".join(map(str,ids)),source_id=src,**x.serialize(),xoff=OFF[x.layout],
               rows=rows,span=span,width=width,unit=unit,size=rows*span,
               old=old,new=new,stratum=old+"-"+new)
        assert restore(z)==x and width>0 and rows*span>0
        result.append(z)
    rank_grid(result[:17])
    return result


def seed(p,run):
    return 77_001+p*7+493_153*run


def draw(q,run):
    return 42 if q["values"]=="script" else 100_000*q["pr"]+10_000*run+q["source_id"]


def sequence(pr,run):
    first,*others=grid(pr)
    Random(seed(pr,run)).shuffle(others)
    return [first,*others]


def verify(write=False):
    cases=[z for pr in SELECT for z in grid(pr)]
    if write:
        write_csv(GRID,cases)
    saved=read(GRID)
    for q,t in zip(cases,saved,strict=True):
        assert {k:str(q.get(k,"")) for k in t}==t and set(q)<=set(t)
    return cases


if __name__=="__main__":
    cli=ArgumentParser()
    cli.add_argument("--record",action="store_true")
    cases=verify(cli.parse_args().record)
    for p in SELECT:
        q=[x for x in cases if x["pr"]==p]
        print(p,len(q),sum(x["panel"] for x in q),sum(x["occurrences"] for x in q))
    print("All",len(cases),sum(x["panel"] for x in cases))
