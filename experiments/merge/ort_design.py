"""Frozen device workload menus, launch descriptors and additional controls for J."""
from itertools import groupby
from math import prod
from random import Random
import argparse
import json

from .build import HERE
from .design import rank_grid,read
from .ort_frame import OPS
from .stats import write_csv

GRID=HERE/"ort_grid.csv"
PUBLIC=HERE/"ort_public.csv"
PHASES=("direct","graph")
BASE=("old","aa","new")
POLICIES=("minimum","maximum","extremes","path","boundary")


def item(shape,out,width,tag,*lists,opt=(),dtype="f32",dist="random",offset=0):
    """A pure Python dispatch descriptor. Lists are encoded in the measurement ledger."""
    assert 0<prod(out)<2**31 and width>0 and prod(out)%width==0
    assert len(shape)<=8 and len(out)<=8 and all(v>0 for v in (*shape,*out))
    return dict(shape=shape,out=out,extra=lists,opt=opt,dtype=dtype,dist=dist,offset=offset,
                rows=prod(out)//width,span=width,width=width,stratum=tag)


def tile(x,r,offset=0):
    y=tuple(a*b for a,b in zip(x,r,strict=True))
    i=max(j for j,s in enumerate(r) if s!=1)
    if prod(x[:i])==1:
        branch,w="copy",prod(x)
    elif i==1:
        branch,w="batch",prod(x[1:])
    else:
        branch,w="general",x[-1]
    return item(x,y,w,branch,r,offset=offset)


def tiles(pr):
    # Repeated families expose the same copy orientations and general branch.
    common=[tile((1,8),(4,1)),tile((2,3),(1,3)),tile((8,1,64),(1,4,1)),
            tile((32,128,8),(2,1,1)),tile((128,128,8),(1,2,1)),
            tile((8,16,16),(2,1,8)),tile((16,32,64),(1,3,4)),
            tile((4,32,17,64),(1,1,4,1)),tile((64,64,32),(1,1,3))]
    common += [tile((1,1,w),(1,512,1)) for w in (1023,1024,1025)]
    common += [tile((64,1,w),(1,16,1)) for w in (1023,1024,1025)]
    common += [tile((1,1,16),(1,65536,1))]
    aux=[]
    if pr==11053:
        # Keep an equal output footprint while varying input work per thread.
        aux+=[tile((1,w),(2**20//w,1)) for w in (64,256,1024,4096,16384,65536,262144)]
        aux+=[tile((64,w),(2**14//w,1)) for w in (64,256,1024,4096)]
        aux+=[tile((64,w),(1,2**14//w)) for w in (16,64,256,1024,4096)]
        for shape,r in [((1,1024),(1024,1)),((1,65536),(16,1)),((64,1024),(1,16)),
                        ((64,256),(1,64)),((64,16),(1,1024))]:
            aux += [tile(shape,r,s) for s in (0,1,2)]
    return common,aux


def trans(x,perm="021",size=4):
    p=tuple(map(int,perm))
    assert sorted(p)==list(range(len(x)))
    y=tuple(x[i] for i in p)
    if perm=="021":
        tag="t32" if x[1]%32==x[2]%32==0 else "t16" if x[1]%16==x[2]%16==0 else "tail"
    else:
        tag="fold" if perm in ("0231","0312") else ("inner" if p[-1]==len(x)-1 else "other")
    return item(x,y,x[-1],tag,p,opt=(size,),dtype={2:"f16",4:"f32"}[size])


def transposes(pr):
    if pr==10891:
        held=[trans((8,16,w),size=2) for w in (15,16,17)]+[
            trans((128,64,w),size=b) for w in (31,32,33,496,512,528) for b in (2,4)]
        held.append(trans((16,128,12,64),"0213",2))
        aux=[trans((m,n,w),size=b) for m in (4,128,512) for n in (32,64)
             for w in (112,128,144,256,511,512,513) for b in (2,4)]
    else:
        held=[trans((4,8,16),"102"),trans((32,64,32),"210"),
              trans((8,32,16,64),"1032"),trans((16,64,17,32),"0321"),
              trans((8,12,64,128),"0231"),trans((8,32,64,128),"0312"),
              trans((8,12,128,64),"0213",2)]
        held+=[trans((16,128,w)) for w in (31,32,33,48)]
        held+=[trans((32,64,16,w),"0213") for w in (63,64,65,256,257)]
        aux=[]
        if pr==8928:
            aux=[trans((8,32,32,w),p) for w in (15,16,17,31,32,33,64,128,256,1024,1025)
                 for p in ("0213","1032","0321")]
    return held,aux


def indexed(x,axis,k,dist="random",index=8,scatter=False):
    idx=(*x[:axis],k,*x[axis+1:])
    out=x if scatter else idx
    at="first" if axis==0 else "last" if axis==len(x)-1 else "middle"
    assert 0<k<=x[axis] and index in (4,8)
    return item(x,out,out[axis],at+("-i64" if index==8 else "-i32"),
                idx,opt=(axis,index),dist=dist)


def gathers(pr):
    core=[indexed((8,8),1,8),indexed((32,48),0,32,index=4),indexed((64,1024),1,1),
          indexed((8,16,128,128),1,8),indexed((32,8,128,512),2,96,index=4),
          indexed((96,32,256),0,64),indexed((1024,1024),0,512,index=4),
          indexed((8,8,512,64),3,32,index=4)]
    core+=[indexed((512,1024),1,w) for w in (511,512,513)]
    core+=[indexed((8,8,256,512),3,w) for w in (127,128,129)]
    core+=[indexed((512,1024),1,512,d) for d in ("same","ordered")]
    aux=[indexed((4,16,256,511),3,256,d,b) for d in ("same","head16","ordered","random")
         for b in (4,8)]
    aux+=[indexed((4,16,511,256),2,256,d,b) for d in ("same","head16","ordered","random")
          for b in (4,8)]
    if pr==11374:
        aux+=[indexed((4,32,512,1023),3,512,d) for d in ("same","ordered","head16")]
    return core,aux


def scatter(x,a,k=None,b=8):
    # Partial coverage on axis zero only. Avoid the historical coalescing bug for
    # partial assignments with nontrivial leading axes. All updates are unique.
    assert a==0 or k is None
    return indexed(x,a,k or x[a],"permutation",b,True)


def scattered():
    return [scatter((32,32),0,8),scatter((16,32),1),scatter((32,1024),1,b=4),
            scatter((64,64,64),1),scatter((32,128,128),2,b=4),scatter((512,512),0,128),
            scatter((8,32,128,32),3),scatter((256,16,32),0,64),
            *[scatter((w,128),0,32) for w in (255,256,257)],
            *[scatter((1024,w),1) for w in (255,256,257)],
            scatter((2,8,32,128),1,b=4),scatter((8,128,16,64),2,b=4)],[]


def slice_case(x,axis,start,end,step=1):
    y=(*x[:axis],len(range(start,end,step)),*x[axis+1:])
    assert 0<=start<end<=x[axis] and x!=y and step>=1
    return item(x,y,y[axis],("last" if axis==len(x)-1 else "first" if axis==0 else "middle")+
                ("-step" if step>1 else ""),opt=(axis,start,end,step))


def sliced():
    return [slice_case((16,32),1,0,16),slice_case((32,128,64),1,3,127),
            slice_case((4,64,16,128),0,1,4),slice_case((64,256),0,1,256//4,2),
            slice_case((4,8,256,1024),3,0,1024,2),slice_case((2,4,8,16,64),3,0,10),
            slice_case((4,32,128,8),2,0,96,3),
            *[slice_case((8,32,1024),2,0,w) for w in (511,512,513)],
            *[slice_case((16,512,256),1,1,w+1) for w in (255,256,257)],
            *[slice_case((256,4,8,32),0,0,w) for w in (127,128,129)]],[]


def split(x,a,parts):
    if isinstance(parts,int):
        assert x[a]%parts==0
        parts=(x[a]//parts,)*parts
    assert sum(parts)==x[a] and len(parts)<64 and min(parts)>0
    st=("equal-cpu" if len(parts)<=32 else "equal-array") if len(set(parts))==1 else "unequal"
    return item(x,x,x[a],st,parts,opt=(a,))


def splits():
    return [split((16,64),1,2),split((64,128),0,4),split((16,32,96),1,2),
            split((16,128,128),1,(32,32,64)),split((16,16,4096),2,4),split((8,32,16,128),1,8),
            split((8,32,256),0,(1,2,5)),split((128,128),1,16),split((128,65536),1,2),
            *[split((1024,w),1,(128,w-128)) for w in (255,256,257)],
            *[split((1024,32*w),1,w) for w in (31,32,33)],
            split((4,256,3072),2,3)],[]


def hot(x,depth,axis,off=0):
    y=(*x[:axis],depth,*x[axis:])
    return item(x,y,depth,("zero" if off==0 else "nonzero")+("-last" if axis==len(x) else "-inner"),
                opt=(axis,depth,off))


def hots():
    return ([hot((4,),2,1),hot((8,32),32,0),hot((64,64),2,2),hot((128,32),16,1,-1),
             hot((8,512),1000,2),hot((1,64),32000,2,-1),
             *[hot((128,32),w,2,d) for w in (127,128,129) for d in (0,-1)],
             *[hot((32,64),w,1) for w in (511,512,513)],
             hot((512,512),4,2,-1)],
            [hot((64,1024),d,2,off) for d in (2,4,8,16,32,64,512) for off in (0,-1)])


def where(shape,variant):
    x=shape
    s=(1,)
    row=(*shape[:-1],1)
    col=(shape[-1],)
    a,b,c=dict(full=(x,x,x),left=(x,s,x),right=(x,x,s),mask=(s,x,x),
               row=(row,x,s),column=(col,s,x),both=(x,row,col))[variant]
    return item(a,x,x[-1],variant,b,c)


def wheres():
    return ([where((8,8),"right"),where((16,32),"mask"),where((64,128),"full"),
             where((4,64,1024),"left"),where((1,12,128,2048),"both"),
             where((4096,64),"row"),where((16,8,128,64),"column"),
             *[where((512,w),v) for w in (511,512,513) for v in ("full","right","row")]],[])


def expand(x,y):
    assert len(x)==len(y) and all(a==1 or a==b for a,b in zip(x,y))
    runs=[a==1 for a,b in zip(x,y) if b!=1]
    n=sum(1 for _ in groupby(runs))
    return item(x,y,y[-1],("fill" if n==1 else "2d" if n==2 else "general"))


def expansions():
    return ([expand((1,),(4096,)),expand((1,1),(32,32)),expand((1,32),(32,32)),
             expand((512,1),(512,512)),expand((1,16,1),(32,16,255)),
             expand((1,8,1,64),(32,8,32,64)),expand((4,1,12,1,64),(4,32,12,16,64)),
             *[expand((1,w),(2048,w)) for w in (255,256,257)],
             *[expand((512,1),(512,w)) for w in (127,128,129)],
             *[expand((8,64,1),(8,64,w)) for w in (511,512,513)]],[])


def scale(x,s,resize=True):
    y=tuple(a*b for a,b in zip(x,s,strict=True))
    tag=("2d" if prod(s[:-2])==1 else "general") if resize else "rank"+str(len(x))
    return item(x,y,y[-1],tag,s)


def scales(pr):
    def a(x,s):
        return scale(x,s,pr==2626)
    return ([a((4,4),(2,2)),a((16,8),(1,2)),a((32,32),(4,4)),a((256,127),(2,2)),
             a((8,12,16),(2,1,2)),a((8,32,64),(1,2,3)),a((4,8,12,16),(1,2,2,2)),
             *[a((8,8,64,w),(1,1,2,1)) for w in (127,128,129)],
             *[a((1,32,32,w),(1,1,2,2)) for w in (255,256,257)],
             *[a((64,128,w),(2,1,1)) for w in (31,32,33)]],
            [a((65536,),(2,)),a((31,),(3,))] if pr==7592 else
            [a((c,h,w),(1,2,2)) for c in (2,16,128) for h,w in ((4,4),(32,32),(64,64))])


def pad(x,p=1,extra=False):
    d=len(x)
    lo=hi=tuple(int(i>=d-2 or extra and i==d-3)*p for i in range(d))
    y=tuple(a+b+c for a,b,c in zip(x,lo,hi))
    return item(x,y,y[-1],"hw" if d in (2,3,4) and not extra else "general",lo,hi)


def padding():
    return ([pad((8,8)),pad((256,256),2),pad((3,224,224),3),pad((64,32,32),extra=True),
             pad((8,16,16,64),extra=True),pad((1,8,4,32,128)),pad((8,32,128,128),3),
             *[pad((8,16,32,w-2)) for w in (63,64,65,127,128,129)],
             *[pad((4,32,64,w-2),extra=True) for w in (127,128,129)]],[])


def public():
    return {
        4233:[trans((64,128,16,64),p) for p in ("0231","0312","0213")],
        6376:[tile((1,1,12800),(1,200,1))],
        6561:[tile((b,1,12800),(1,200,1)) for b in (5,1)],
        9648:[tile((1,64,16,32),(2,1,16,1))],
        10891:[trans((3072,64,512),size=b) for b in (2,4)],
        11053:([tile((128,128,128),r) for r in ((4,1,8),(5,1,7),(1,7,5),(1,8,4))]
               +[tile((1024,1024),(m,1)) for m in (2,4,8,16,23,32)]
               +[tile((1024,1024),r) for r in ((1,2),(1,8),(1,32),(2,16),(4,8),(7,5),(8,4),(16,2))]),
        11374:[indexed((4,32,512,1023),3,512),indexed((4,32,1023,512),2,512)],
        12175:[split((16,32,4608),2,3)],
        13641:[slice_case((8,12,2048,1024),2,1,2048),slice_case((8,12,1024,2047),3,0,1024)]
    }


def targets():
    examples=public()
    anchors={k:v[0] for k,v in examples.items()}
    anchors.update({
        2624:expand((1,256),(8192,256)),
        2626:scale((512,512),(2,2)),
        2628:scatter((4096,256),0,2048),
        3799:where((8,12,256,256),"right"),
        4012:hot((8,128),30522,2),
        4753:slice_case((32,128,4096),1,0,127),
        4989:indexed((1024,2048),1,1024),
        7592:scale((4,64,64,64),(1,1,2,2),False),
        8154:indexed((8,12,256,511),3,256),
        8408:pad((8,64,64,64)),
        8928:trans((32,64,32,128),"1032"),
    })
    assert set(anchors)==set(OPS)
    return anchors


def workload(pr):
    op=OPS[pr]
    if op=="tile":
        return tiles(pr)
    if op=="transpose":
        return transposes(pr)
    if op in ("upsample","resize"):
        return scales(pr)
    if op=="gather_elements":
        return gathers(pr)
    return dict(expand=expansions,scatter_elements=scattered,where=wheres,onehot=hots,
                pad=padding,slice=sliced,split=splits)[op]()


def control(pr,x):
    # Only the additional arm differs, both submitted arms are always unmodified.
    if pr==12175 and x["stratum"].startswith("equal"):
        return "generic"
    if pr==10891 and x["stratum"]=="t32":
        return "tile16"
    if pr==8408 and x["stratum"]=="hw":
        return "generic"
    if pr==13641:
        return "unfold"
    if pr==11374 and len(x["shape"])>2:
        return "unfold"
    return ""


def json_line(x):
    return json.dumps(x,separators=(",",":"))


def grid(pr):
    anchor=targets()[pr]
    examples=public().get(pr,[])
    held,extras=workload(pr)
    assert len(held)==16 and not any(row in examples for row in held)
    menu=[anchor,*held]
    assert len({json_line(x) for x in menu})==17
    for x in examples+extras:
        if x not in menu:
            menu.append(x)
    out=[]
    for j,inputs in enumerate(menu):
        unshifted=dict(inputs,offset=0)
        ident=menu.index(unshifted)
        out.append(dict(pr=pr,op=OPS[pr],index=j,core=int(j<17),dev=int(j==0),
                        public=examples.index(inputs)+1 if inputs in examples else 0,
                        control=control(pr,inputs),source_id=ident,**inputs))
    rank_grid(out[:17])
    for x in out[17:]:
        x["size"]=prod(x["out"])
        x.update({k:"" for k in POLICIES})
    return out


def arms(x):
    return (*BASE,x["control"]) if x["control"] else BASE


def seed(run):
    return 172902+run*704271


def sequence(run):
    rng=Random(seed(run))
    changes=list(OPS)
    rng.shuffle(changes)
    for pr in changes:
        dev,*extras=grid(pr)
        rng.shuffle(extras)
        yield dev
        yield from extras


def state(x):
    return {k:(json_line(v) if isinstance(v,tuple) else v) for k,v in x.items()}


def records():
    return [state(x) for pr in OPS for x in grid(pr)]


def verify(write=False):
    rows=records()
    examples=sorted((x for x in rows if x["public"]),key=lambda x:(x["pr"],x["public"]))
    for path,data in ((GRID,rows),(PUBLIC,examples)):
        if write:
            write_csv(path,data)
        assert read(path)==[{k:str(v) for k,v in x.items()} for x in data],path
    return len(rows),len(examples)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--record",action="store_true")
    print("All, public",verify(p.parse_args().record))
