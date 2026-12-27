"""A power of two and two equidistant comparison points in the same workload."""
from argparse import ArgumentParser
from collections import Counter,defaultdict
from functools import lru_cache
import json
from random import Random

from . import neighbors_design as base, neighbors_budget_design as ranking, light_design as light
from .build import HERE
from .design import read,write

PANEL={**{p:("framework" if f=="FW" else "later") for p,f in base.FRAME.items()},
       **dict.fromkeys(light.MAIN,"light")}
CANDIDATES=HERE/"triplets_candidates.csv"
GRID=HERE/"triplets_grid.csv"
MANIFEST=HERE/"triplets_frame.csv"
ORIGINS=HERE/"triplets_origins.csv"
CAP=8
VAL=8617
CENTERS=("lower","power","upper")
RULES=(*CENTERS,"minimum","maximum","extremes","path")
ALL=(*RULES,"symmetric","uniform")


def order_seed(p):
    return 9651281+p*661


def launch_seed(p,r):
    return 12594247+p*100000+10009*r


def input_seed(p,r):
    return p*100000+10000*r+VAL


def values(b):
    assert b>=16 and b&(b-1)==0
    out=tuple(b+level*(b//4)+step for level in (-1,0,1) for step in (-1,0,1))
    assert tuple(sorted(set(out)))==out and len(out)==9
    assert sum(out)==b*9 and out[0]+out[-1]==b*2
    return out


def tag(p,t):
    return t["params"] if p in light.MAIN else base.key(t)


def context(p):
    if p in light.MAIN:
        ts=light.construct(p)[0]
        prior={t["params"] for t in ts}
        pub=[t for t in ts if t["source"]=="public"]
    else:
        ts=base.BUILD[base.FRAME[p]](p)
        pub=[ts[int(q["index"])] for q in read(base.ORIGINS) if int(q["pr"])==p]
        prior={tag(p,v) for v in ts}|{tag(p,v) for v in base.construct(p)[0]}
    return prior,pub


def axes(p,t):
    if p not in light.MAIN:
        return base.axes(t)
    params=json.loads(t["params"])
    return {k:v for k,v in params.items() if k in light.LOWER}


def edit(p,t,k,v):
    if p in light.MAIN:
        q={**json.loads(t["params"]),k:v}
        assert v>=light.LOWER[k]
        return dict(pr=p,source="triplets",size=light.size(p,q),params=base.encode(q),stratum=light.path(p,q))
    return base.edited(t,k,v)


def size(p,t):
    return t["size"] if p in light.MAIN else ranking.size(t)


def clean(p,t,i):
    if p in light.MAIN:
        return dict(t,index=i)
    return dict(base.clean(t,i),source_id=VAL)


def legal(p,t,k,v):
    if p in light.MAIN:
        return "" if v>=light.LOWER[k] else "below_domain"
    return base.direction(t,k,v)


def priorities(records,tags):
    """Store fixed orders. Symmetric and uniform policies are distributions over orders."""
    assert len(records)==9
    small=sorted(range(9),key=lambda j:(records[j]["size"],j))
    ext=list(ranking.alternate(small))
    d={c:[3*j+1,3*j+2,3*j] for j,c in enumerate(CENTERS)}
    d.update(minimum=small[:3],maximum=small[::-1][:3],extremes=ext[:3])
    seen=set(tags)
    special=[]
    for i in ext:
        s=records[i]["stratum"]
        if s not in seen:
            seen.add(s)
            special.append(i)
    d["path"]=ranking.prioritize(special,ext)[:3]
    assert tuple(d)==RULES
    assert all(len(set(z))==len(z)==3 for z in d.values())
    return d


def choose(pool,groups,p,overlap,types):
    """Uniform permutation within axis. Visit axes in shuffled cycles."""
    rnd=Random(order_seed(p)+1009*overlap)
    queues=defaultdict(list)
    pool=[q for q in pool if q["status"]=="candidate" and bool(q["reused"])==overlap]
    for q in pool:
        queues[q["axis"]].append(q)
    for key in sorted(queues):
        rnd.shuffle(queues[key])
    chosen=[]
    while len(chosen)<CAP:
        keys=sorted(k for k,v in queues.items() if v)
        if not keys:
            break
        rnd.shuffle(keys)
        for k in keys:
            if len(chosen)==CAP:
                break
            q=queues[k].pop()
            vals=groups[q["id"]]
            if types.intersection(vals):
                q["status"]="shared"
                continue
            types.update(vals)
            q["selected"]=len(chosen)
            q["status"]="included"
            chosen.append(q)
    for v in pool:
        if v["status"]=="candidate":
            v["status"]="cap"
    return chosen


@lru_cache(maxsize=None)
def construct(p):
    prior,pub=context(p)
    panel=PANEL[p]
    tags={q["stratum"] for q in pub}
    candidates=[]
    groups={}
    origins={}
    sources=[]
    for t in pub:
        j=t["index"]
        src=tag(p,t)
        arguments=axes(p,t)
        sources.append(dict(pr=p,panel=panel,origin=j,params=src,axes=base.encode(arguments),stratum=t["stratum"]))
        for k,m in arguments.items():
            for power in range(4,m.bit_length()):
                b=1<<power
                ns=values(b)
                if ns[-1]>m:
                    continue
                idx=len(candidates)
                c=dict(pr=p,panel=panel,id=idx,origin=j,axis=k,original=m,b=b,selected="",duplicate="",reused="")
                candidates.append(c)
                blocked=next((issue for n in ns if (issue:=legal(p,t,k,n))),"")
                if blocked:
                    c["status"]=blocked
                    continue
                signatures=tuple(tag(p,edit(p,t,k,n)) for n in ns)
                assert len(set(signatures))==9
                first=origins.setdefault(signatures,idx)
                c["reused"]=len(set(signatures)&prior)
                if first!=idx:
                    c.update(status="duplicate",duplicate=first)
                else:
                    c.update(status="candidate")
                    groups[idx]=signatures
    types=set()
    fresh=choose(candidates,groups,p,False,types)
    overlap=choose(candidates,groups,p,True,types)
    chosen=fresh+overlap
    assert not any(t["status"]=="candidate" for t in candidates)
    tasks=[]
    grid=[]
    src={t["index"]:t for t in pub}
    for q in chosen:
        k=q["axis"]
        cells=[]
        for slot,n in enumerate(values(q["b"])):
            j=len(tasks)
            t=clean(p,edit(p,src[q["origin"]],k,n),j)
            tasks.append(t)
            assert tag(p,t)==groups[q["id"]][slot] and (q["reused"] or tag(p,t) not in prior)
            c=dict(panel=panel,pr=p,index=j,domain="overlap" if q["reused"] else "fresh",
                   reused=int(tag(p,t) in prior),set=q["selected"],id=q["id"],slot=slot,origin=q["origin"],
                   axis=k,original=q["original"],b=q["b"],center=CENTERS[slot//3],step=slot%3-1,
                   value=n,size=size(p,t),stratum=t["stratum"],params=tag(p,t))
            cells.append(c)
        assert sum(v["reused"] for v in cells)==q["reused"]
        orders=priorities(cells,tags)
        for z,c in enumerate(cells):
            c.update({k:v.index(z)+1 if z in v else "" for k,v in orders.items()})
        grid.extend(cells)
    assert len(tasks)==len({tag(p,t) for t in tasks})==9*len(chosen)
    statuses=Counter(t["status"] for t in candidates)
    nt=sum(int(t["reused"]>0) for t in candidates if t["id"] in groups)
    info=dict(panel=panel,pr=p,public=len(pub),proposals=len(candidates),unique=len(origins),
              invalid=len(candidates)-len(origins)-statuses["duplicate"],duplicate=statuses["duplicate"],
              overlapping=nt,fresh=len(groups)-nt,shared=statuses["shared"],beyond=statuses["cap"],
              fresh_sets=len(fresh),overlap_sets=len(overlap),
              sets=len(chosen),inputs=len(tasks),axes=len({v["axis"] for v in chosen}))
    return info,sources,candidates,grid,tasks


def frame():
    return tuple(p for p in PANEL if construct(p)[-1])


def schedule(p,r):
    seq=list(construct(p)[-1])
    Random(launch_seed(p,r)).shuffle(seq)
    return seq


def verify(save=False):
    built=[construct(p) for p in PANEL]
    summary=[group[0] for group in built]
    origins,pool,cells=([item for group in built for item in group[i]] for i in (1,2,3))
    assert len(origins)==171+16
    fresh=[v for v in cells if v["domain"]=="fresh"]
    assert len(fresh)==1404 and Counter(v["panel"] for v in fresh)==dict(later=648,framework=576,light=180)
    assert set(PANEL)-{v["pr"] for v in fresh}=={1853}
    assert set(PANEL)==set(frame()) and len(cells)==2835
    assert Counter(v["panel"] for v in cells if v["domain"]=="overlap")==dict(later=621,framework=504,light=306)
    assert not any(v["reused"] for v in fresh)
    assert all(len(v)==9*info["sets"] for info,_,_,_,v in built)
    for path,records in ((CANDIDATES,pool),(GRID,cells),(MANIFEST,summary),(ORIGINS,origins)):
        if save:
            assert not path.exists()
            write(path,records)
        assert read(path)==[{k:str(v) for k,v in t.items()} for t in records],path
    return cells


if __name__=="__main__":
    parser=ArgumentParser()
    parser.add_argument("--freeze",action="store_true")
    tab=verify(parser.parse_args().freeze)
    print("PRs",len(frame()),"sets",len(tab)//9,"inputs",len(tab))
    print(Counter(v["pr"] for v in tab))
