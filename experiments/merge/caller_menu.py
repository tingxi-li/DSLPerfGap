"""Model call arguments only. Never read a speedup or keep/drop a measured deployment."""
from argparse import ArgumentParser
from collections import Counter,defaultdict
from dataclasses import asdict
from functools import lru_cache
from itertools import product
import json
from math import prod

from . import bias_design as bias, coat_design as coat, later_contexts as later
from . import rms_model_plan as rms, unflagged_plan as UF, warper_design as warper
from .neighbors_design import FRAME,HERE,I,J,K,L,F,read,write,encode,key,clean,construct
from .neighbors_budget_design import size
from .site_origins import FILTERS,TILES

CALLS=HERE/"caller_calls.csv"
GRID=HERE/"caller_grid.csv"
OFFSET=100000
SIZES={11053:32,46170:20,122970:76,40941:120,45312:120,78409:108,72225:56,38602:20,
       77098:16,**{p:4*len(keys) for p,keys in UF.KEYS.items()}}
assert set(SIZES)==set(FRAME) and sum(SIZES.values())==624
PRS=tuple(sorted(SIZES))


def task(p,z):
    f=FRAME[p]
    q=construct(p)[0][0].copy()
    if f=="I":
        m,n=z
        q.update(m=m,n=n,y=1,z=1,stride=1,k=0,dist="default",rows=m,span=n,width=n,
                 stratum=I.path(p,n,m,1,0))
    elif f=="J":
        q.update(z)
        q.update(control=J.control(p,z))
    elif f=="K":
        m,n,h,g=z
        x=K.item(m,n,"fp32","aligned",h,g,"standard")
        old,new=(K.route(p,x,side) for side in ("old","new"))
        w=n*h//(g or 1)
        q.update(m=m,n=n,spatial=h,groups=g,dtype="fp32",layout="aligned",values="standard",
                 xoff=0,woff=0,boff=0,rows=m*(g or 1),span=w,width=w,old=old,new=new,stratum=old+"-"+new)
    elif f=="L":
        rows,span,w,unit=L.axes(p,z)
        old,new=(L.route(p,z,after) for after in (False,True))
        q.update(z.serialize())
        q.update(xoff=0,rows=rows,span=span,width=w,unit=unit,old=old,new=new,stratum=old+"-"+new)
    else:
        assert f=="FW"
        extent,w,tag=F.features(p,z)
        q.update(asdict(z))
        q.update(rows=1,span=extent,width=w,stratum=tag)
    q["size"]=q["rows"]*q["span"]
    return clean(q,OFFSET)


def new_cases():
    filters={v["name"]:v for v in read(FILTERS)}
    for p,k in UF.ALL:
        for c in UF.plan(p,k,0):
            name=f'{c["context"]} batch={c["batch"]} n={c["length"]} {c["dtype"]}'
            params=[]
            for a in UF.sites(c):
                shape=tuple(a["shape"])
                b,n,*dims=shape
                if p==UF.ARG:
                    z=shape
                elif p==UF.SCAN:
                    z=L.Work(shape,(),"fp32","sign")
                elif p==UF.MASK:
                    z=L.Work(shape,(1,1,0),"fp16","uniform")
                elif p==UF.DW:
                    f=filters[a["name"]]
                    assert int(f["channels"])==n
                    args=(3,3)+tuple(int(f[j]) for j in ("stride","pad","dilation"))
                    z=L.Work(shape,args,"fp32","ternary")
                elif p in (UF.FOUR,UF.THREE):
                    h,w=dims
                    z=J.trans(shape if p==UF.FOUR else (b,n,h*w),"0231" if p==UF.FOUR else "021",
                              2 if c["dtype"]=="f16" else 4)
                elif p==UF.LOG:
                    z=F.S(b,n,F.F)
                else:
                    assert p==UF.PRE
                    h,w=dims
                    z=F.S(b,n,F.F,inner=h*w,mode=1)
                params.append(z)
            assert len(params)==c["sites"]
            yield p,k,name,params
    for k in rms.MODELS:
        for t in rms.plan(k,0):
            name=f'{t["context"]} batch={t["batch"]} n={t["prompt"]} prefix={t["prefix"]} bf16'
            yield 77098,k,name,[F.S(t["rows"],t["width"],F.B)]*t["sites"]


def older_cases():
    tiles=read(TILES)
    groups=read(HERE/"guard_sites.csv")
    for c in later.menu():
        if c.pr==11053:
            zs=[]
            for v in tiles:
                if (v["entry"],int(v["batch"]),int(v["size"]))!=(c.key,c.batch,c.size):
                    continue
                assert int(v["site"])==len(zs)
                if int(v["identity"]):
                    zs.append(None)
                    continue
                u=J.tile(tuple(json.loads(v["shape"])),tuple(json.loads(v["repeat"])))
                assert list(u["out"])==json.loads(v["out"])
                u["dtype"]={"float":"f32","int32":"i32","int64":"i64"}[v["dtype"]]
                zs.append(u)
        elif c.pr==46170:
            zs=[]
            for v in groups:
                if (v["model"],int(v["index"]))!=(c.model,c.index):
                    continue
                assert int(v["site"])==len(zs)
                m,n,*spatial=json.loads(v["shape"])
                assert (prod(spatial)*n)==int(v["span"])*int(v["groups"])
                zs.append((m,n,prod(spatial),int(v["groups"])))
        elif c.pr==122970:
            design={"score_path":later.scores,"score_fp":later.fp}[c.study]
            t,=[v for v in design.grid(c.key) if v["index"]==c.index]
            zs=[(t["rows"],t["n"],1,0)]*c.sites
        else:
            continue
        assert len(zs)==c.sites
        yield c.pr,c.model,c.case,zs
    for k,b,t in product(coat.MODELS,coat.BATCHES,coat.DTYPES):
        zs=[F.S(a["m"],a["n"],t,inner=a["inner"]) for a in
            (coat.spec(s,b,t,"together") for s in coat.sites(k))]
        yield 38602,k,f"{t} batch={b} together",zs
    for k in bias.models():
        if k in bias.CACHED:
            continue
        for t,b in product(bias.DTYPES,bias.BATCHES):
            zs=[F.S(s["m"],s["n"],{"fp32":F.F,"fp16":F.H}[t],inner=s["inner"],k=s["k"],
                    mode=int(s["axis"]==0)) for s in bias.sites(k)]
            yield 72225,k,f"{t} batch={b}",zs
    for key_ in warper.KEYS:
        for a,k in product(warper.contexts(key_),warper.KS):
            t=warper.spec(key_,a,k)
            name=f'{a} batch={t["batch"]} prefix={t["prefix"]} k={k}'
            for p in warper.changes(k):
                yield p,key_,name,[F.S(t["batch"],t["vocab"],F.F,k=k,mode=1)]


@lru_cache(maxsize=1)
def inventory():
    cases=sorted([*older_cases(),*new_cases()],key=lambda x:x[:3])
    assert len({x[:3] for x in cases})==len(cases)==624
    assert Counter(x[0] for x in cases)==SIZES
    active=defaultdict(dict)
    groups=[]
    for p,m,k,ops in cases:
        assert ops and (None not in ops or (p,m,len(ops))==(11053,"SSD",1))
        ids=[]
        for z in ops:
            if z is None:
                ids.append(None)
                continue
            q=task(p,z)
            sig=key(q)
            assert active[p].setdefault(sig,q)==q
            ids.append(sig)
        groups.append((p,m,k,ids))
    return active,groups


@lru_cache(maxsize=None)
def menu(p):
    records,groups=inventory()
    calls=[]
    unique=sorted(records[p])
    lookup={v:i+OFFSET for i,v in enumerate(unique)}
    tasks={i:dict(records[p][sig],index=i) for sig,i in lookup.items()}
    pub={key(v):v["index"] for v,w in zip(construct(p)[0],construct(p)[2],strict=True)
         if w["overlap"]=="public" and p!=72225}
    for a,m,k,x in groups:
        if p==a:
            calls.extend(dict(pr=p,model=m,setting=k,site=j,sites=len(x),active=int(v is not None),
                              index=lookup[v] if v is not None else "") for j,v in enumerate(x))
    rows=[]
    for i,q in tasks.items():
        matches=[c for c in calls if c["index"]==i]
        rows.append(dict(pr=p,index=i,frame=FRAME[p],phase="direct" if p==10441 else "graph",
                         params=key(q),idtype="int64" if p==72225 else "",width=q["width"],
                         elements=size(q),stratum=q["stratum"],public=pub.get(key(q),""),
                         sites=len(matches),settings=len({(c["model"],c["setting"]) for c in matches}),
                         models=len({c["model"] for c in matches})))
    assert len(rows)>=2
    return tasks,rows,calls


def check(save=False):
    rows,calls=[],[]
    for p in PRS:
        tasks,r,c=menu(p)
        print(p,SIZES[p],len(c),len(r),sum(t["public"]!="" for t in r))
        rows.extend(r)
        calls.extend(c)
    assert sum(1-x["active"] for x in calls)==1
    for path,items in ((GRID,rows),(CALLS,calls)):
        if save:
            assert not path.exists()
            write(path,items)
        assert read(path)==[{k:str(v) for k,v in t.items()} for t in items]
        print(path.name,len(items))


if __name__=="__main__":
    parser=ArgumentParser()
    parser.add_argument("--save",action="store_true")
    check(parser.parse_args().save)
