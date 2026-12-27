"""Fixed plans from only the original GroupNorm site screens."""
from argparse import ArgumentParser
from collections import Counter
from functools import lru_cache
import json

from .build import HERE,RESULTS
from .design import read
from .graph_report import by,extract,process
from .partitions import hashed,source
from .stats import data,write_csv

SCORE=HERE/"rollout_scores.csv"
INPUT=HERE/"rollout_batches.csv"
FIELDS=("model","size","batch")
MODELS=("resnet","bit","unet")
COMPARE=(("early","late"),("small","wide"),("best","worst"))
PERFORMANCE=("best","worst","accepted")
SCOPES=("first","last","all","guard","early","late","small","wide","both",*PERFORMANCE)


def selection(calls):
    idx=list(range(len(calls)))
    assert [x["site"] for x in calls]==idx and len({x["name"] for x in calls})==len(calls)
    groups=by(calls,("signature",))
    k=sum(len(g)//2 for g in groups.values())
    assert k>0
    rank=lambda attr:sorted(idx,key=lambda i:calls[i][attr])
    size,fit=rank("width"),rank("delta0")
    early,late=[],[]
    for g in groups.values():
        n=len(g)//2
        if not n:
            continue
        early.extend(x["site"] for x in g[:n])
        late.extend(x["site"] for x in g[-n:])
    plans=dict(first=[0],last=[len(calls)-1],all=idx,guard=[i for i in idx if calls[i]["width"]<=8192],
               early=early,late=late,small=size[:k],wide=size[-k:],both=size[:k]+size[-k:],
               best=fit[:k],worst=fit[-k:],accepted=[i for i in idx if calls[i]["ratio0"]<=1/1.1])
    for a,b in COMPARE:
        assert len(plans[a])==len(plans[b])==k and not set(plans[a])&set(plans[b])
    tally=lambda group:Counter(calls[i]["signature"] for i in group)
    assert tally(early)==tally(late) and tuple(plans)==SCOPES
    return {a:sorted(v) for a,v in plans.items()}


def screen(records):
    assert all(x.get("run",0)==0 for x in records)
    req,tr=[],[]
    extract("sites",[x for x in records if x.get("phase")=="op" or x["kind"]=="trace"],req,[],tr)
    scores=by([x for x in process(req,"sites") if x["arm"]=="new" and x["prep"]=="evict"],FIELDS)
    for t in sorted(tr,key=lambda x:tuple(x[k] for k in FIELDS)):
        info={k:t[k] for k in FIELDS}
        times={x["index"]:x for x in scores[tuple(info.values())]}
        assert len(times)==len(t["signatures"])
        nodes={name:p for p in t["signatures"] for name in p["sites"]}
        settings=[]
        for j,name in enumerate(t["order"]):
            node=nodes[name]
            sig=node["index"]
            assert node["count"]==len(node["sites"])
            settings.append(dict(**info,site=j,name=name,signature=sig,width=node["width"],node=hashed(node),
                                 delta0=times[sig]["delta"],ratio0=times[sig]["ratio"],valid=times[sig]["valid"]))
        choices=selection(settings)
        for item in settings:
            yield dict(**item,**{k:int(item["site"] in v) for k,v in choices.items()})


def settings():
    for model in MODELS:
        yield from screen(data(RESULTS/"sites"/f"gn-{model}-0.jsonl.gz"))


def batches():
    for key in by(list(settings()),FIELDS):
        model,size,b=key
        recipe="noise" if model=="unet" else "vision"
        for trial in range(3):
            for j,(origin,ids,loc,digests) in enumerate(source(recipe,model,size,b,(),5+trial)):
                yield dict(model=model,size=size,batch=b,run=trial,fold=5+trial,request=j,origin=origin,
                           labels=" ".join(map(str,ids)),identity=hashed(loc),rows=" ".join(digests))


def audit_batches():
    prev=read(HERE/"partitions.csv")
    former={v for x in prev if x["recipe"] in ("vision","noise") for v in x["rows"].split()}
    oldids={(x["origin"],s) for x in prev if x["recipe"] in ("vision","noise") for s in x["sources"].split()}
    data_rows=read(INPUT)
    assert len(data_rows)==144
    distinct=set()
    for key,g in by(data_rows,FIELDS).items():
        assert len(g)==18
        assert sorted((int(x["run"]),int(x["request"])) for x in g)==[(r,j) for r in range(3) for j in range(6)]
        seen,labels=set(),set()
        for x in g:
            ids=[(x["origin"],v) for v in x["labels"].split()]
            digests=x["rows"].split()
            assert hashed(list(map(int,x["labels"].split())))==x["identity"]
            assert len(set(digests))==len(digests)==len(set(ids))==len(ids)
            assert not (seen|former).intersection(digests) and not (labels|oldids).intersection(ids)
            seen.update(digests)
            labels.update(ids)
            distinct.update(ids)
    return Counter(k for k,v in distinct)


@lru_cache(None)
def sites():
    rows=read(SCORE)
    for x in rows:
        for k in ("site","size","batch","signature","width","valid",*SCOPES):
            x[k]=int(x[k])
        for k in ("delta0","ratio0"):
            x[k]=float(x[k])
    return by(rows,FIELDS)


def plans(key,order,signatures):
    calls=sites()[key]
    assert [x["name"] for x in calls]==order
    assert all(hashed(signatures[x["signature"]])==x["node"] for x in calls)
    selected=selection(calls)
    assert all(ids==[x["site"] for x in calls if x[k]] for k,ids in selected.items())
    return dict(stock="stock",old={},aa={},
                **{k:{order[i]:"new" for i in v} for k,v in selected.items()})


def verify_screen():
    assert [{k:str(v) for k,v in x.items()} for x in settings()]==read(SCORE)


def main(args):
    if args.record:
        write_csv(SCORE,list(settings()))
        write_csv(INPUT,list(batches()))
    if args.source:
        assert read(INPUT)==[{k:str(v) for k,v in x.items()} for x in batches()]
    verify_screen()
    print(audit_batches())
    for key,calls in sites().items():
        p=selection(calls)
        print(key,len(calls),len(p["early"]),len(p["accepted"]),sum(not x["valid"] for x in calls))


if __name__=="__main__":
    cli=ArgumentParser()
    cli.add_argument("--record",action="store_true")
    cli.add_argument("--source",action="store_true")
    main(cli.parse_args())
