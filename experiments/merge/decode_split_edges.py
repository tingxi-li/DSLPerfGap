"""M2d. Match previous and next length by document, retaining all endpoint copies."""
from itertools import product
from statistics import median,mean

from .decode_split_design import LENGTHS,setting,alter
from .graph_report import by

EDGES=tuple((a,b) for a,b in zip(LENGTHS,LENGTHS[1:]) if b==a+1)
LEVELS=("old","new","undo","s8","s16","s32")


def roles():
    for arm in LEVELS:
        yield arm,(arm,)
    yield "change",("new","old")
    yield "old_dup",("aa","old")
    yield "new_dup",("bb","new")


def value(q,arms):
    if len(arms)==1:
        return median(q[arms[0]])
    a,b=arms
    return median(u-v for u,v in zip(q[a],q[b],strict=True))


def transitions(obs,proofs):
    docs={}
    for z in proofs:
        key=z["model"],z["run"],z["request"]
        assert docs.setdefault(key,z["doc"])==z["doc"]
    for (k,r,i,c),group in sorted(by(obs,("model","run","request","copies")).items()):
        rows={t["n"]:t["samples"] for t in group}
        assert set(rows)==set(LENGTHS) and len(group)==len(rows)
        for a,b in EDGES:
            for name,arms in roles():
                configs=alter(name,arms)
                for alt,(l,h) in enumerate(product(configs,repeat=2)):
                    left=value(rows[a],l)
                    right=value(rows[b],h)
                    yield dict(model=k,run=r,request=i,doc=docs[k,r,i],copies=c,first=a,second=b,
                               contrast=name,alternative=alt,left=" ".join(l),right=" ".join(h),
                               us_left=left,us_right=right,delta=right-left)


def labels(edges,summary,direction):
    flags={(q["model"],q["copies"],q["n"]):q for q in summary if q["contrast"]=="change"}
    columns=("model","copies","first","second","contrast")
    for idx,g in sorted(by(edges,columns).items()):
        k,c,a,b,label=idx
        values=by(g,("run","alternative"))
        assert len(values)==3*len(alter(label,dict(roles())[label]))**2
        assert all(len(rows)==len({w["doc"] for w in rows})==5 for rows in values.values())
        ready=[flags[k,c,n] for n in (a,b)]
        valid=min(t["valid"] for t in ready)
        stable=min(t["stable"] for t in ready)
        check=[z["delta"] for z in g if z["run"]]
        lo=min(check)
        hi=max(check)
        stats=[median(z["delta"] for z in values[r,0]) for r in range(3)]
        info=dict(zip(columns,idx))
        for n,t in ((a,"before"),(b,"after")):
            for arm in ("old","new"):
                layout=setting(n,arm)
                info[t+"_pages"]=layout["pages"]
                for key in ("used","width"):
                    info["_".join((t,arm,key))]=layout[key]
        yield dict(**info,valid=valid,stable=stable,delta=mean(stats[1:]),delta0=stats[0],
                   delta1=stats[1],delta2=stats[2],lo=lo,hi=hi,sign=direction(valid,stable,lo,hi,0),
                   half=direction(valid,stable,lo,hi,.5),alternatives=len(values)//3)
