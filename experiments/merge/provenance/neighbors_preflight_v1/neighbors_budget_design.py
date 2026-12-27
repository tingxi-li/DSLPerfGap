"""Deterministic orderings using parameter records only, prior to any new timing."""
from argparse import ArgumentParser
from .neighbors_design import FRAME, HERE, read, write, construct, prod, L

ORDER=HERE/"neighbors_order.csv"
COSTS=(.1,.25,1.,5.,30.)
BUDGETS=(1,2,5,10,20)
POLICIES=("minimum","maximum","extremes","unit","boundary","path","small")
TRIALS=8192


def size(q):
    """Count logical input and output elements, no dtype or activation weights."""
    f=FRAME[q["pr"]]
    if f=="I":
        return q["n"]*q["m"]+q["m"]
    if f=="J":
        return prod(q["shape"])+prod(q["out"])
    if f=="K":
        return 2*q["m"]*q["n"]*q["spatial"]
    if f=="L":
        return prod(L.restore(q).shape)+q["size"]
    return q["m"]*q["n"]*q["inner"]+q["size"]


def alternate(seq):
    for j in range(len(seq)):
        yield seq[j//2] if j%2==0 else seq[-1-j//2]


def prioritize(u,rest):
    return list(dict.fromkeys([*u,*rest]))


def schedules(p):
    tasks,edges,table=construct(p)
    pub=[x["index"] for x in table if x["overlap"]=="public"]
    extras=[x["index"] for x in table if x["overlap"]!="public"]
    low=sorted(extras,key=lambda i:(size(tasks[i]),i))
    ext=list(alternate(low))
    orders=dict(minimum=low, maximum=low[::-1], extremes=ext)
    # At matching priority use the previously frozen source order, then axis order.
    # Within each origin and axis, test the positive unit step first.
    proposals=[e for e in edges if e["status"]=="test"]
    orders["unit"]=prioritize((e["target"] for x in ("plus","minus")
                               for e in proposals if e["action"]==x), ext)
    # Try a pair straddling the power-of-two boundary before starting another pair.
    # A previously measured boundary in the public suite needs no additional test.
    pairs={}
    for e in proposals:
        if e["action"].startswith("power"):
            pairs.setdefault((e["index"],e["axis"]),{})[e["action"]]=e["target"]
    boundary=[u[k] for u in pairs.values() for k in ("power","power_up","power_down") if k in u]
    orders["boundary"]=prioritize(boundary,ext)
    seen={tasks[i]["stratum"] for i in pub}
    other=[]
    for i in ext:
        tag=tasks[i]["stratum"]
        if tag not in seen:
            seen.add(tag)
            other.append(i)
    orders["path"]=prioritize(other,ext)
    orders["small"]=prioritize((e["target"] for e in proposals if e["action"]=="small"),ext)
    assert tuple(orders)==POLICIES and all(sorted(g)==extras for g in orders.values())
    assert len(extras)>=max(BUDGETS)
    return tasks,orders,len(other)


def ledger():
    for p in FRAME:
        tasks,orders,unseen=schedules(p)
        for i in sorted(orders["minimum"]):
            yield dict(pr=p,index=i,size=size(tasks[i]),stratum=tasks[i]["stratum"],additional=unseen,
                       **{k:ids.index(i)+1 for k,ids in orders.items()})


def verify(save=False):
    rows=list(ledger())
    if save:
        assert not ORDER.exists()
        write(ORDER,rows)
    assert read(ORDER)==[{k:str(v) for k,v in x.items()} for x in rows]
    print("Scheduled",len(rows),"inputs",len(POLICIES),"policies")


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("--freeze",action="store_true")
    verify(p.parse_args().freeze)
