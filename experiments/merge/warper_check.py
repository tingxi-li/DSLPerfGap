"""Validate the nested checks and matched conditions without loading model weights."""
from collections import Counter
from itertools import groupby
from math import isfinite
import re

from .bias_check import check_time
from .build import RESULTS
from .framework_check import validate_manifest
from .stats import data
from .warper_design import BLOCKS,KEYS,PRS,STAGES,doc_order,documents,names,order,seed,verify
from .warper_nodes import check


def flags(z):
    values=("raw","ranked","valid_ids","unique","gather","filtered")
    assert z["valid"]==all(z[x] for x in values)
    assert not z["same_order"] or z["same_set"]
    return z["valid"]


def verify_arm(z,a):
    result=flags(z)
    if a=="native":
        assert result
    return result


def unpack(raw,key,r,smoke,root=RESULTS):
    assets,pin=verify()
    env,study=raw[:2]
    baseline=[t for t in validate_manifest(root) if int(t["pr"]) in PRS]
    assert env["seed"]==seed(key,r) and env["packages"]["transformers"]==pin[0]["version"]
    assert study["kind"]=="model" and study["model"]==key and study["run"]==r and study["smoke"]==smoke
    assert study["cudnn"]>0 and study["source"]==pin and study["baseline"]==baseline
    source,=[t for t in pin if t["key"]==key]
    assert study["implementation"]==source["module"] and study["layers"]>0
    assert [{k:str(v) for k,v in t.items()} for t in study["weights"]]==[t for t in assets if t["model"]==key]
    todo=iter(raw[2:-2])
    pos=0
    bad=[]
    for context,bag in groupby(order(key,r),key=lambda z:z["context"]):
        seq=list(bag)
        frame=next(todo)
        docs=documents(seq[0],r)
        if smoke:
            docs=docs[:1]
        assert frame["kind"]=="series" and frame["context"]==context and docs==frame["docs"]
        hashes=frame["hashes"]
        assert set(hashes)==set(map(str,range(len(docs))))
        assert all(set(h)=={"ids","cache","logits"} and all(re.fullmatch("[0-9a-f]{64}",v)
                   for v in h.values()) for h in hashes.values())
        for c in seq:
            def take(kind,j=None):
                record=next(todo)
                assert record["kind"]==kind and record["pos"]==pos and record["run"]==r
                assert record.get("doc")==j and all(record[k]==v for k,v in c.items())
                return record
            head=take("case")
            arms=names(c["k"])
            indexes=[0] if smoke else doc_order(c,r)
            assert head["order"]==indexes and head["arms"]==list(arms)
            graphs={}
            valid=True
            failures=[]
            for _ in arms:
                item=take("capture")
                a=item["arm"]
                assert a not in graphs and a in arms
                graphs[a]=item["nodes"]
                assert set(item["checks"])==set(STAGES)
                for s,v in item["checks"].items():
                    if not verify_arm(v,a):
                        valid=False
                        failures.append(f"{a}-{s}-direct")
            setup=take("setup")
            descriptors=check(c,graphs)
            assert setup["paths"]==descriptors and setup["valid"]==valid and setup["seconds"]>0
            checks=[]
            measures=[]
            for j in indexes:
                inp=take("input",j)
                assert inp["logits"]==hashes[str(j)]["logits"] and re.fullmatch("[0-9a-f]{64}",inp["result"])
                assert all(len(inp[k])==c["batch"] for k in ("cut","ties","kept"))
                for cut,tie,n in zip(inp["cut"],inp["ties"],inp["kept"],strict=True):
                    assert isfinite(cut) and 1<=tie<=n and n-tie<c["k"]<=n<=c["vocab"]
                phases=set()
                for _ in STAGES:
                    q=take("check",j)
                    phase=q["phase"]
                    assert phase not in phases and phase in STAGES
                    assert q["stage"]=="before" and set(q["arms"])==set(arms) and q["clear"]
                    phases.add(phase)
                    good=True
                    for a,v in q["arms"].items():
                        if not verify_arm(v,a):
                            failures.append(f"{a}-{phase}-{j}-before")
                            valid=good=False
                    if setup["valid"] and good and not smoke:
                        t=take("time",j)
                        check_time(t,arms,phase,None if phase=="model" else "evict",1,BLOCKS)
                        measures.append(t)
                        after=take("check",j)
                        assert after["stage"]=="after" and after["phase"]==phase and after["clear"]
                        assert set(after["arms"])==set(arms)
                        for a,v in after["arms"].items():
                            if not verify_arm(v,a):
                                failures.append(f"{a}-{phase}-{j}-after")
                                valid=False
                    if phase=="model":
                        checks.append(dict(doc=j,task=docs[j][0]["task"],logits=inp["logits"],result=inp["result"],
                            ids=hashes[str(j)]["ids"],cache=hashes[str(j)]["cache"],
                            ties=sum(x>1 for x in inp["ties"]),retained=sum(inp["kept"]),
                            extra=sum(x-c["k"] for x in inp["kept"]),added=sum(x>c["k"] for x in inp["kept"]),
                            tie_max=max(inp["ties"]),**{a+"_set":int(v["same_set"]) for a,v in q["arms"].items()},
                            **{a+"_order":int(v["same_order"]) for a,v in q["arms"].items()}))
            end=take("finish")
            assert end["valid"]==valid and end["times"]==len(measures) and end["seconds"]>setup["seconds"]
            if not valid:
                bad.append([context,c["k"]])
            status=dict(**c,run=r,valid=int(valid),times=len(measures),failures="|".join(failures),
                        setup_s=setup["seconds"],total_s=end["seconds"],common_nodes=graphs["native"]["model_count"],
                        signature=graphs["native"]["model"],**{"launches_"+a:n for a,n in descriptors.items()})
            yield status,checks,measures
            pos+=1
        intact=next(todo)
        assert intact["kind"]=="intact" and intact["context"]==context and intact["hashes"]==hashes
    assert next(todo,None) is None and raw[-2]["kind"]=="complete"
    assert raw[-2]["failures"]==bad and pos==raw[-2]["count"]


def load(folder,smoke=False,root=RESULTS,keys=KEYS):
    for key in keys:
        for r in ([3] if smoke else [0,1,2]):
            yield from unpack(data(folder/f"{key}-{r}.jsonl.gz"),key,r,smoke,root)


def preflight(folder,keys=KEYS):
    stats=Counter()
    for c,checks,samples in load(folder,True,keys=keys):
        stats[c["model"],c["valid"]]+=1
        if not c["valid"]:
            print(c["model"],c["k"],c["context"],c["failures"][:160])
    print("preflight",stats)
