"""One-argument perturbations of the paired upstream inputs, without timing-based ranking."""
from argparse import ArgumentParser
from collections import Counter
from dataclasses import asdict
from functools import lru_cache
from itertools import chain
import json
from math import prod
from random import Random

from . import ggml_design as I, ort_design as J, aten_design as K, lanes_design as L, framework_design as F
from .build import HERE
from .design import read, write

ORIGINS=HERE/"neighbors_origins.csv"
GRID=HERE/"neighbors_grid.csv"
EDITS=HERE/"neighbors_edits.csv"
GROUPS={"I":(10441,),"J":(4233,10891,11053),"K":(46170,122970),"L":(103314,115013,125362),
        "FW":(32396,38602,40941,45312,51131,72225,77098,78409)}
FRAME={p:f for f,ps in GROUPS.items() for p in ps}
BUILD={"I":I.inputs,"J":J.grid,"K":K.grid,"L":L.grid,"FW":F.grid}
PUBLIC={"I":3,"J":23,"K":13,"L":68,"FW":64}
FIELDS={"I":"m n y z stride k dist","J":"shape out extra opt dtype dist offset",
        "K":"m n spatial dtype groups layout values xoff woff boff",
        "L":"shape params dtype values layout xoff","FW":"m n t inner k groups mode dist flags"}
SEED_SLOT=7649
MENUS=("minus","plus","half","small","power_down","power","power_up")


def encode(x):
    return json.dumps(x,sort_keys=True,separators=(",",":"))


def key(q):
    return encode({k:q[k] for k in FIELDS[FRAME[q["pr"]]].split()})


def sources():
    """Use the old screen only to identify the fixed paired panels."""
    from .augment import split, ROOT
    out=[]
    for meta,_,public,_ in split(ROOT):
        p=meta["pr"]
        assert FRAME[p]==meta["frame"]
        assert meta["phase"]==("direct" if FRAME[p]=="I" else "graph")
        original=BUILD[FRAME[p]](p)
        for j in sorted(public):
            r=original[j]
            assert j==r["index"] and r["public"] and r["pr"]==p
            out.append(dict(pr=p,frame=FRAME[p],op=r.get("op","argmax"),index=j,
                            phase=meta["phase"],url=meta["url"],params=key(r)))
    assert Counter(x["frame"] for x in out)==PUBLIC
    return out


def shape(q):
    f=FRAME[q["pr"]]
    if f=="J":
        return q["shape"]
    if f=="L":
        return L.restore(q).shape
    raise ValueError(f)


def axes(q):
    """Only genuine independent dimensions or output arities. Fixed metadata is unchanged."""
    p=q["pr"]
    f=FRAME[p]
    if f in ("J","L"):
        result={f"d{i}":v for i,v in enumerate(shape(q))}
        if p==11053:
            result.update({f"r{i}":v for i,v in enumerate(q["extra"][0])})
        return result
    names={10441:"m n",46170:"m n spatial",122970:"m n",32396:"m n inner",
           38602:"m n inner",40941:"n k",45312:"m n k",51131:"m n inner",
           72225:"n inner k" if q.get("mode")==1 else "m n inner k",
           77098:"m n",78409:"m n k"}
    return {k:q[k] for k in names[p].split()}


def minimum(q,k):
    """Lower edge of the supported measurement domain, not a framework guarantee."""
    p=q["pr"]
    if p in (4233,10891,103314):
        return 2  # no cuBLAS/copy or single-row scan fallback
    if p==11053 and k.startswith("r"):
        rest=list(q["extra"][0])
        rest[int(k[1:])]=1
        return 2 if prod(rest)==1 else 1
    if p==125362 and k in ("d2","d3"):
        return L.restore(q).params[int(k[1:])-2]  # stride one, no padding
    if k=="n":
        if p==46170:
            return q["groups"]
        if p in (40941,45312) and q["k"]>=127:
            return 4*q["k"]//3+1  # both historical wrappers require k < 0.75 n from n=128
        if p in (40941,45312,78409):
            return q["k"]*(4 if p==78409 else 1)+1
        if p in (10441,122970,32396,38602,77098,72225):
            return 2
    if k=="k" and p==78409:
        return 2
    return 1


def direction(q,k,n):
    if n==axes(q)[k]:
        return "unchanged"
    if n<minimum(q,k):
        return "below_domain"
    if q["pr"]==46170 and k=="n" and n%q["groups"]:
        return "nondivisible"
    if k=="k":
        if q["pr"] in (40941,45312) and n>=q["n"]:
            return "full_selection"
        if q["pr"] in (40941,45312) and q["n"]>=128 and 4*n>=3*q["n"]:
            return "outside_branch"
        if q["pr"]==78409 and 4*n>=q["n"]:
            return "outside_branch"
    return ""


def proposed(q,k):
    v=axes(q)[k]
    b=1<<(v.bit_length()-1)
    low=minimum(q,k)
    return dict(zip(MENUS,(v-1,v+1,max(low,v//2),low,b-1,b,b+1),strict=True))


def replace_one(values,idx,v):
    return (*values[:idx],v,*values[idx+1:])


def edited(q,k,v):
    p=q["pr"]
    f=FRAME[p]
    assert not direction(q,k,v)
    args=dict(axes(q),**{k:v})
    if f=="I":
        m,n=args["m"],args["n"]
        out=dict(q,m=m,n=n,rows=m,width=n,span=n,size=m*n,stratum=I.path(p,n,m,q["stride"],q["k"]))
    elif f=="J":
        dims=shape(q)
        j=int(k[1:])
        if k.startswith("d"):
            dims=replace_one(dims,j,v)
        if p==11053:
            reps=q["extra"][0]
            if k.startswith("r"):
                reps=replace_one(reps,j,v)
            z=J.tile(dims,reps)
        else:
            z=J.trans(dims,"".join(map(str,q["extra"][0])),q["opt"][0])
        out=dict(q,**z)
        out.update(size=prod(z["out"]),control=J.control(p,z))
    elif f=="K":
        m,n=args["m"],args["n"]
        h,g=args.get("spatial",1),q["groups"]
        a=K.item(m,n,q["dtype"],q["layout"],h,g,q["values"])
        old,new=[K.route(p,a,side) for side in ("old","new")]
        count=m*(g or 1)
        width=n*h//(g or 1)
        out=dict(q,m=m,n=n,spatial=h,rows=count,width=width,span=width,size=count*width,
                 old=old,new=new,stratum=old+"-"+new)
    elif f=="L":
        u=L.restore(q)
        z=u._replace(shape=replace_one(u.shape,int(k[1:]),v))
        assert prod(z.shape)<2**31 and min(L.output(p,z))>0
        rows,span,width,unit=L.axes(p,z)
        old,new=[L.route(p,z,j) for j in (False,True)]
        out=dict(q,**z.serialize())
        out.update(rows=rows,width=width,span=span,size=rows*span,unit=unit,
                   old=old,new=new,stratum=old+"-"+new)
    else:
        z=F.S(**{j:args.get(j,q[j]) for j in F.S.__annotations__})
        size,width,tag=F.features(p,z)
        out=dict(q,**asdict(z))
        out.update(rows=1,span=size,width=width,size=size,stratum=tag)
    assert axes(out)==args
    assert all(out[j]==q[j] for j in FIELDS[f].split() if j not in (k,"shape","out","extra"))
    return out


def clean(t,idx):
    """Keep only measurement inputs, never the preceding study's selection flags."""
    f=FRAME[t["pr"]]
    r={k:t[k] for k in FIELDS[f].split()}
    for k in ("rows","span","width","stratum","control","old","new","unit","op","pr"):
        if k in t:
            r[k]=t[k]
    r["size"]=r["rows"]*r["span"]
    assert 0<r["size"]<2**31
    if "size" in t:
        assert r["size"]==t["size"]
    if f=="FW":
        assert 0<r["m"]*r["n"]*r["inner"]<2**31
    r.update(index=idx,source_id=SEED_SLOT)
    return r


@lru_cache(maxsize=None)
def construct(p):
    f=FRAME[p]
    panel=[x for x in read(ORIGINS) if int(x["pr"])==p]
    original=BUILD[f](p)
    prior={key(x):x["index"] for x in original}
    public={int(x["index"]):x for x in panel}
    assert len(public)==len(panel)>0
    tasks,edges,ids=[],[],{}
    def insert(t):
        signature=key(t)
        if signature not in ids:
            i=len(tasks)
            ids[signature]=i
            tasks.append(clean(t,i))
        i=ids[signature]
        assert clean(t,i)==tasks[i]
        return i
    for j,s in public.items():
        assert key(original[j])==s["params"] and prior[s["params"]]==j
        insert(original[j])
    for j in public:
        q=original[j]
        i=ids[key(q)]
        for k,v in axes(q).items():
            for action,n in proposed(q,k).items():
                reason=direction(q,k,n)
                target=""
                if not reason:
                    t=edited(q,k,n)
                    target=insert(t)
                    if target<len(public):
                        reason="other_public"
                edges.append(dict(pr=p,frame=f,index=i,original=j,axis=k,base=v,
                                  action=action,value=n,status=reason or "test",target=target))
    table=[]
    for i,t in enumerate(tasks):
        j=prior.get(key(t))
        reuse="public" if i<len(public) else "new" if j is None else "held" if 1<=j<=16 else "other"
        table.append(dict(pr=p,frame=f,index=i,prior_index="" if j is None else j,
                          overlap=reuse,size=t["size"],width=t["width"],stratum=t["stratum"],
                          params=key(t)))
    return tasks,edges,table


def schedule(p,run):
    tasks=list(construct(p)[0])
    Random(launch_seed(p,run)).shuffle(tasks)
    return tasks


def launch_seed(p,run):
    return 7410027+100000*p+10007*run


def input_seed(p,run):
    return 100000*p+10000*run+SEED_SLOT


def verify(save=False):
    def check(file,rows):
        if save:
            assert not file.exists(), file
            write(file,rows)
        assert read(file)==[{k:str(v) for k,v in t.items()} for t in rows],file
    check(ORIGINS,sources())
    grid=list(chain.from_iterable(construct(p)[2] for p in FRAME))
    attempts=list(chain.from_iterable(construct(p)[1] for p in FRAME))
    check(GRID,grid)
    check(EDITS,attempts)
    print(len(grid),"unique inputs",Counter(t["overlap"] for t in grid))
    print(len(attempts),"attempts including duplicates",Counter(t["status"] for t in attempts))


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("--freeze",action="store_true")
    verify(p.parse_args().freeze)
