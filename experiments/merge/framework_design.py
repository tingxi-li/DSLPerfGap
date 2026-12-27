"""Pre-timing workloads, public metadata and review orderings."""
from argparse import ArgumentParser
from dataclasses import asdict,replace
from random import Random
from .build import HERE
from .design import rank_grid,read
from .framework_frame import ATTEMPT,verify as frame
from .framework_public import F,H,B,S,gn,prelu,select,top,anchors,dims,PROXY,EVIDENCE
from .stats import write_csv

GRID=HERE/"framework_grid.csv"
SOURCES=HERE/"framework_sources.csv"
PHASES=("graph","direct")
BASE=("old","aa","new")
POLICIES=("minimum","maximum","extremes","path","boundary")
DT={F:"float",H:"half",B:"nv_bfloat16"}
GROUPS={
    "flow":tuple(pr for pr in ATTEMPT if pr<20000),
    "soft":(29404,30217,31630,31821,32396,38602,38992,40612,46535),
    "norm":(39167,39596,43118,43226,50362,65711,76890,77098,77337,78321),
    "index":(28458,51131,72225,72623),
    "top":(21087,30403,40941,45312,78409),
}


def soft(pr):
    if pr in (3853,4058,4977):
        small=(4,15,16,17) if pr==4977 else (32,33,63,64)
        return ([S(8192,n) for n in small]+
                [S(1024,n) for n in (127,128,129,1023,1024,1025)]+
                [S(4,1024),S(128,4096),S(128,8192),S(4096,32,F),S(4096,256,F),S(1024,2048,F)])
    if pr==46535:
        return ([S(m,n) for m in (1,32) for n in (65536,99999,100000,100001,131072)]+
                [S(4,99999,F),S(4,100000,F),S(4,100001,F),S(1,8192,F),S(4,4096,H,16),S(128,1024)])
    if pr in (29404,30217,31821):
        return ([S(1024,n) for n in (4,31,32,33,127,128,129,319,320,321,1024)]+
                [S(1025,128),S(512,128,F),S(512,319,F),S(8,128,H,64),S(8,256,F,512)])
    t=F if pr in (31630,32396) else H
    return ([S(2048,n,F) for n in (31,32,33,128,320,1023,1024,1025,4096)]+
            [S(1,128,t,d) for d in (7,8,9,32,256)]+[S(64,512,F,16),S(1,4096,F,128)])


def norm(pr):
    if pr==6842:
        return [S(m,n,t) for m,t in ((64,F),(2048,H)) for n in (64,128,256,512,768,1024,2048,8192)]
    if pr==77098:
        return ([S(128,n,B) for n in (4095,4096,4097,4104,8192)]+
                [S(m,32768,B) for m in (1023,1024,1025)]+
                [S(m,n,t) for t in (B,F) for m,n in ((1,768),(8,1024),(64,4096),(2048,4096))])
    if pr in (39596,9373):
        t=F if pr==39596 else H
        return [gn(m,c,h,w,g,u,l) for l in (0,1)
                for m,c,h,w,g,u in ((1,32,1,1,4,F),(1,64,1,31,8,t),(1,64,1,32,8,t),
                    (1,64,1,33,8,t),(2,320,16,16,32,t),(4,256,64,64,32,t),
                    (8,192,56,56,32,F),(8,128,31,33,16,F))]
    if pr==65711:
        return ([S(2048,n) for n in (127,128,129,512,1023,1024,1025,4096,4098,8192,12288,16384)]+
                [S(8,4096),S(8,4096,F),S(4096,768,F),S(256,32768,F)])
    if pr==43226:
        return ([S(m,n) for m in (32,2048) for n in (1024,2048,3071,3072,3073,4096)]+
                [S(8,3072,F),S(512,3072,F),S(8192,3072,F),S(8192,3072)])
    if pr in (9195,50362):
        return ([S(8192,n) for n in (32,64,128,255,256,257,510,511,512,1022,1023,1024,1025)]+
                [S(32,1020,F),S(2048,1024,F),S(1024,2048,F)])
    if pr in (76890,77337,78321,9518):
        return ([S(1024,n) for n in (768,1024,1025,1152,1536,2048,3072,4095,4096,4097,8192,12288,16384)]+
                [S(8,2048),S(8,8192,F),S(1024,1152,F)])
    return ([S(2048,n) for n in (64,512,767,768,1023,1024,1025,1280,1536,1792,2048,4096)]+
            [S(1,1024),S(16,1024,F),S(2048,1024,F),S(2048,768,F)])


def indexing(pr):
    if pr in (3987,6869,51131):
        if pr==51131:
            return [prelu(16,256,w,m,t) for m in (0,1,2,3) for w,t in ((32,H),(1023,H),(1024,H),(1024,F))]
        return [prelu(16,256,w,m) for m in (0,1) for w in (1,7,8,9,1023,1024,1025,4096)]
    if pr==7381:
        return ([select(8,1024,128,256,F,p) for p in ("iid","hot16","same","cycle")]+
                [select(16,1024,w,128,F) for w in (1,7,8,9,127,128,129,512)]+
                [select(1,128,128,64,F,p) for p in ("iid","hot16","same","cycle")])
    if pr==72225:
        return [S(1,8192,H,w,4096,mode=a,dist=d) for a in (0,1) for w in (7,8,128,129) for d in ("iid","same")]
    return ([select(16,1024,128,1024,H,p) for p in ("iid","hot16","same","cycle")]+
            [select(8,2048,w,2048) for w in (1,7,8,9,127,128,129,130)]+
            [select(1,8192,1024,512,F,p) for p in ("iid","hot16","same","cycle")])


def selection(pr):
    if pr==30403:
        return [top(m,n,k) for m in (64,2048,2049,8192) for n,k in ((20,1),(128,10),(1024,128),(1025,32))]
    if pr==78409:
        return ([top(1,32768,k) for k in (2,8,31,32,33,127,128,129,4096)]+
                [top(m,n,16) for m,n in ((1,19999),(1,20000),(21,9999),(21,10000),
                                           (512,2999),(512,3000),(4096,1024))])
    if pr==40941:
        return ([top(m,n,k) for m in (1,2) for n,k in ((1023,128),(1024,128),(1025,128),
                (8192,8),(8192,128),(8192,1024))]+[top(1,32768,k) for k in (1,32,256,2048)])
    if pr==45312:
        return [top(m,n,k) for m in (1,64) for n in (1024,32768) for k in (1,5,20,128)]
    return [top(m,n,k) for m in (1,16) for n,k in ((1023,16),(1024,16),(1025,16),
            (65536,32),(65536,33),(65536,127),(65536,128),(65536,129))]


def hold(pr):
    op=ATTEMPT[pr]
    if op in ("softmax","logsoftmax"):
        return soft(pr)
    if op in ("layer","fused_layer","group","rms"):
        return norm(pr)
    return selection(pr) if op=="topk" else indexing(pr)


def vector(n):
    return 4 if n%4==0 else 2 if n%2==0 else 1


def features(pr,x):
    """Output size, boundary variable and pre-measurement control-flow proxy."""
    m,n,w,k=x.m,x.n,x.inner,x.k
    op=ATTEMPT[pr]
    if op=="topk":
        if pr==30403:
            path=(n<=1024,k>=128,m<=2048)
        elif pr==10009:
            path=(m==1,k<=32,k<=128)
        elif pr==21087:
            path=(n<=1024 or k>=128,k<=32)
        elif pr==40941:
            path=(m==1 and n>=1024,k<5)
        elif pr==45312:
            path=(max(1,min(k//5,5)),n<=1024)
        else:
            cutoff=next(v for u,v in ((20,20000),(40,10000),(80,8000),(199,5000),
                                       (799,3000),(4000,800),(2**31,400)) if m<=u)
            path=(n>=cutoff,k<=32,k<=128)
        return m*k,(m if pr==30403 else k),str(path)
    if op in ("segment","gather","gather_nd"):
        return (1 if op=="gather_nd" else m)*k*w,w,str((x.mode,vector(w),x.dist))
    if op=="group":
        return m*n*w,w,str((x.mode,vector(w),n//x.groups))
    if op=="prelu":
        return m*n*w,w,str((x.mode,vector(w)))
    if op=="rms":
        return m*n,n,str((m<=1024 and n//m>=32,n%8==0,x.t))
    if op in ("layer","fused_layer"):
        if pr in (39167,43118,43226):
            path=(n==(3072 if pr==43226 else 1024),n%8==0)
        elif pr in (76890,77337,78321):
            path=(n>1024,n==4096,n%256==0,x.t)
        else:
            path=(n<=1024,vector(n),n&(n-1)==0)
        return m*n,n,str(path)
    if w!=1:
        path=("inner",vector(w))
    elif pr in (29404,30217,31821):
        path=("short",n==128 and m%4==0,n<320,vector(n))
    else:
        path=("last",n<=32,n<=1024,n>=100000,vector(n))
    return m*n*w,n,str(path)


def diagnostic(pr,menu):
    if pr==50362:
        yield from (replace(u,flags=1) for u in menu)
    if pr==40941:
        yield from (replace(u,mode=0) for u in menu if u.m==1)
    if pr==43118:
        yield from (S(4096,n,t) for t in (H,F) for n in (768,1024,1280,1536,1792,2048,4096))
    if pr==72225:
        yield from (replace(u,mode=0) for u in menu if u.mode==1)
    if pr==76890:
        yield from (S(1024,n,H) for n in (2560,4608,5120,81920,102400))


def grid(pr):
    a=anchors()[pr]
    public=dims().get(pr,[])
    held=hold(pr)
    assert len(held)==16 and not set(held).intersection(public)
    core=[a,*held]
    assert len(set(core))==len(core)
    base=core+[x for x in public if x not in core]
    all_inputs=list(dict.fromkeys([*base,*diagnostic(pr,base)]))
    rows=[]
    for i,x in enumerate(all_inputs):
        assert min(x.m,x.n,x.k,x.inner,x.groups)>0
        assert x.t in DT and x.m*x.n*x.inner<2**31 and x.n%x.groups==0
        # Hold the data fixed across flags, axes, distributions, layouts and k.
        twin=next(u for u in all_inputs if (u.m,u.n,u.inner,u.t)==(x.m,x.n,x.inner,x.t))
        size,width,stratum=features(pr,x)
        rec=dict(pr=pr,op=ATTEMPT[pr],index=i,core=int(i<17),dev=int(i==0),
                 public=(public.index(x)+1 if x in public else 0),extra=int(i>=len(base)),
                 source_id=all_inputs.index(twin),**asdict(x),rows=1,span=size,width=width,stratum=stratum)
        rows.append(rec)
    rank_grid(rows[:17])
    for r in rows[17:]:
        r.update(size=r["span"],**{k:"" for k in POLICIES})
    return rows


def source_notes():
    info=frame()
    rows=[]
    for pr,op in ATTEMPT.items():
        if pr in EVIDENCE:
            kind,where,note=EVIDENCE[pr]
        else:
            where="image0" if pr==43118 else "body/title"
            kind,note="proxy",PROXY[pr][1]
        rows.append(dict(pr=pr,op=op,url=info[pr]["url"],where=where,kind=kind,
                         matched=len(dims().get(pr,[])),note=note))
    return rows


def seed(group,run):
    return 125941731+int(run)*2700213+list(GROUPS).index(group)*100199


def inp_seed(case,run):
    return 10**9*(run+1)+int(case["pr"])*1024+int(case["source_id"])


def order(group,run):
    cases=[r for pr in GROUPS[group] for r in grid(pr)]
    rng=Random(seed(group,run))
    rng.shuffle(cases)
    return sorted(cases,key=lambda r:0 if r["dev"] else 1 if r["core"] else 2)


def media(folder):
    from hashlib import sha256
    import json
    rows=[]
    for p,i,url in json.loads((folder/"links.json").read_text()):
        if p in (30217,43118,45312,46535,77098,78321,78409) and (p not in (77098,78409) or (p==77098)==(i==0)):
            rows.append(dict(pr=p,image=i,url=url,sha256=sha256((folder/f"{p}-{i}.png").read_bytes()).hexdigest()))
    return rows


def verify(write=False,images=None):
    tasks=[p for prs in GROUPS.values() for p in prs]
    assert len(tasks)==len(ATTEMPT) and set(tasks)==set(ATTEMPT)
    cases=[r for pr in ATTEMPT for r in grid(pr)]
    notes=source_notes()
    source=HERE/"framework_images.csv"
    def checked(f,expected):
        if write:
            write_csv(f,expected)
        assert read(f)==[{k:str(v) for k,v in t.items()} for t in expected],f
    checked(GRID,cases)
    checked(SOURCES,notes)
    if images:
        checked(source,media(images))
    assert len(read(source))==9
    for case in cases:
        if case["core"]:
            assert all(0<=case[k]<=16 for k in POLICIES)
        assert case["size"] and case["size"]<2**31
    return cases


if __name__=="__main__":
    from pathlib import Path
    p=ArgumentParser(description=__doc__)
    p.add_argument("--write",action="store_true")
    p.add_argument("--images",type=Path)
    values=verify(**vars(p.parse_args()))
    print(len(values),"operator configurations",sum(r["public"]>0 for r in values),"documented")
    for group in GROUPS:
        print(group,len(GROUPS[group]),len(order(group,0)))
