"""K. Explicit author panels, a disjoint 16-query menu per change, control families."""
from argparse import ArgumentParser
from random import Random

from .aten_evidence import EVIDENCE,EXAMPLES
from .aten_frame import SELECT
from .build import HERE
from .design import rank_grid,read
from .stats import write_csv

GRID=HERE/"aten_grid.csv"
ANCHOR={38557:(0,"fp16"),46170:(2,"fp32"),67977:(0,"fp32"),70271:(0,"fp32"),
        83971:(0,"bf16"),107287:(42,"fp32"),122970:(93,"fp32"),144679:(5,"fp32")}
OFFSETS={"aligned":(0,0,0),"x1":(1,0,0),"x4":(4,0,0),"scale1":(0,1,0),
         "scale2":(0,2,0),"scale4":(0,4,0),"bias1":(0,0,1),"both1":(0,1,1)}
ITEMSIZE={"fp32":4,"fp16":2,"bf16":2}
PHASES=("direct","graph")
ARMS=("old","aa","new")
FIXED=("minimum","maximum","extremes","boundary","path")


def offset(layout):
    return OFFSETS[layout]


def item(m,n,d="fp32",layout="aligned",h=1,g=0,values="standard"):
    return (m,n,d,layout,h,g,values)


def published(pr):
    items={}
    for x in read(EXAMPLES):
        if int(x["pr"])==pr:
            m,n,h,j=map(lambda k:int(x[k]),("rows","width","spatial","ordinal"))
            key=item(m,n,x["dtype"],h=h,g=8 if pr==46170 else 0)
            items.setdefault(key,[]).append(j)
            if (j,x["dtype"])==ANCHOR[pr]:
                dev=key
    assert dev in items
    return dev,items


def held(pr):
    op=SELECT[pr]
    if op=="group":
        # Change in parallel reduction at D*H=512, one-dimensional special case
        # and old spatial cutoff H=256. The paired blocks hold C/G=64.
        grid=[item(1,32,g=8),item(32,128,g=32),item(128,512,"fp16",g=8),item(8,128,h=196,g=8)]
        grid += [item(32,512,h=h,g=8) for h in (1,2,7,8,9,255,256,257)]
        grid += [item(16,256,"fp16",h=h,g=16) for h in (31,32,33,1024)]
        return grid
    if op=="masked":
        return [item(m,n,d) for m,d in ((16,"fp32"),(4096,"fp16"))
                for n in (128,511,512,513,768,1023,1024,1025)]
    if op=="layer":
        d="bf16" if pr==83971 else "fp32"
        u="bf16" if d=="bf16" else "fp16"
        grid=[item(1,256,d),item(16,768,d),item(128,1536,u),
              item(8192,8192,u),item(1024,4096,d),item(2048,4096,u)]
        grid += [item(4096,n,d) for n in (1023,1024,1025)]
        grid += [item(256,n,u) for n in (511,512,513)]
        grid += [item(4096,1024,d,v) for v in ("x1","scale1","bias1","scale4")]
        return grid
    return [item(64,256),item(1,16384,"fp16"),item(1024,32768),item(512,4096,"fp32","x1"),
            *[item(2048,n) for n in (1023,1024,1025,2047,2048,2049)],
            *[item(1024,n,"fp16") for n in (9215,9216,9217)],
            *[item(512,n) for n in (12255,12256,12257)]]


def controls(pr,examples):
    op=SELECT[pr]
    if pr==107287:
        # Never drop non-multiples of four. They form a natural control.
        for m,n,d,*_ in examples:
            for tag in ("x1","scale1","bias1","scale4"):
                yield "panel_offset",item(m,n,d,tag)
    if op=="layer":
        d="bf16" if pr==83971 else "fp32"
        for m in (32,4096):
            for n in (1023,1024,1025):
                for layout in OFFSETS:
                    yield "layout",item(m,n,d,layout,values="affine")
    elif op=="group":
        for m in (1,32):
            for n,g in ((512,8),(512,32)):
                for h in (1,2,7,8,9,31,32,33,255,256,257):
                    yield "reduction",item(m,n,"fp32",h=h,g=g,values="affine")
    elif op=="masked":
        for value in ("standard","dense","sparse"):
            for m in (10,1024):
                for w in (511,512,513,767,768,769,1023,1024,1025):
                    yield "mask",item(m,w,"fp32",values=value)
    else:
        # Neighboring, aligned and nonaligned layouts near the dispatch gates.
        for pivot in (1024,2048,9216,12256):
            for dx in (-4,-1,0,1,4):
                for layout in ("aligned","x1"):
                    yield "softmax_edge",item(1536,pivot+dx,layout=layout)
        if pr==122970:
            for m,n,d,*_ in examples:
                yield "panel_offset",item(m,n,d,"x1")
        if pr==144679:
            for m,n,d,*_ in examples:
                yield "next_boundary",item(m,n+1024,d)


def route(pr,x,side):
    m,n,d,layout,h,g,_=x
    size=ITEMSIZE[d]
    xoff,woff,boff=offset(layout)
    new=side=="new"
    op=SELECT[pr]
    if op=="group":
        if not new:
            return "simple" if h<256 else "channel"
        return ("warp" if n*h//g<512 else "block")+("-1d" if h==1 else "-iter")
    if op=="layer":
        fast=(pr!=67977 or new) and (d!="bf16" or pr==107287 or (pr==83971 and new))
        fast=fast and n%4==0 and xoff%4==0
        if pr==107287 and new:
            fast=fast and woff%4==boff%4==0
        return "vector" if fast else "two"
    if op=="masked":
        return "masked" if n<=(1024 if new else 512) else "fallback"
    if n<=(2048 if pr==144679 and new else 1024):
        return "persistent"
    if pr==144679 and new and n<=9*1024:
        return "register"
    if pr==144679 or (pr==122970 and new):
        # A100's default shared memory per block, without opt-in.
        if n<(49152-128)//size and n%(16//size)==0 and (xoff*size)%16==0:
            return "shared"
    return "general"


def grid(pr):
    dev,examples=published(pr)
    queries=held(pr)
    assert len(queries)==len(set(queries))==16 and not set(queries).intersection(examples)
    controls_list=list(controls(pr,examples))
    items=[("anchor",dev),*(("query",t) for t in queries),
           *(("panel",t) for t in examples if t!=dev),*controls_list]
    sources={}
    all_rows=[]
    assert len({x for _,x in items})==len(items)
    for i,(stage,x) in enumerate(items):
        m,n,d,layout,h,g,values=x
        base=m,n,d,h,g
        src=sources.setdefault(base,len(sources))
        assert m*n*h<2**31 and (not g or n%g==0)
        group=SELECT[pr]=="group"
        rows=m*g if group else m
        width=n*h//g if group else n
        old=route(pr,x,"old")
        new=route(pr,x,"new")
        trials=examples.get(x,[])
        panel=int(bool(trials))
        equivalent=bool(trials) and pr in (46170,107287,122970,144679)
        printed=equivalent and (pr!=122970 or min(trials)<5 or max(trials)>=93)
        a=dict(pr=pr,op=SELECT[pr],index=i,stage=stage,core=int(i<=16),dev=int(i==0),
               panel=panel,public=int(bool(equivalent)),visible=int(bool(printed)),
               evidence=EVIDENCE[pr][0] if panel else "",occurrences=len(trials),
               ordinal=" ".join(map(str,trials)),source_id=src,
               m=m,n=n,dtype=d,layout=layout,spatial=h,groups=g,values=values,
               xoff=offset(layout)[0],woff=offset(layout)[1],boff=offset(layout)[2],
               rows=rows,width=width,span=width,size=rows*width,
               old=old,new=new,stratum=old+"-"+new)
        assert a["size"]==m*n*h
        all_rows.append(a)
    rank_grid(all_rows[:17])
    return all_rows


def seed(pr,run):
    return 198211+pr*7+314159*run


def draw(x,run):
    return x["pr"]*100_000+run*10_000+x["source_id"]


def sequence(pr,run):
    first,*queries=grid(pr)
    Random(seed(pr,run)).shuffle(queries)
    return [first,*queries]


def verify(write=False):
    cases=[z for pr in SELECT for z in grid(pr)]
    if write:
        write_csv(GRID,cases)
    archived=read(GRID)
    assert len(cases)==len(archived)
    for q,t in zip(cases,archived,strict=True):
        assert {k:str(q.get(k,"")) for k in t}==t and set(q)<=set(t)
    return cases


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("--record",action="store_true")
    args=p.parse_args()
    rows=verify(args.record)
    for pr in SELECT:
        g=grid(pr)
        print(pr,len(g),sum(q["panel"] for q in g),sum(q["size"] for q in g)/1e9,
              len(set(t["stratum"] for t in g[:17])))
