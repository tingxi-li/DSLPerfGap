"""Trace one failed first-pass comparison back to an input and a specific branch."""
import csv
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
import gzip
import json
import struct

HERE=Path(__file__).resolve().parent
RAW=HERE/"results"
N,K,WIDTH,SLOTS=6667,5000,256,5
TRIGGER=N//2+1
ARMS=("old","aa","new")
MODES=("original","minus1","minus2")


def predicted(order,sentinel=True):
    """Return possible tail event, refill rank and the full predicted parent output."""
    lane=order[TRIGGER]%WIDTH
    ranks=[r for r,i in enumerate(order) if i%WIDTH==lane]
    emit=ranks.index(TRIGGER)
    remain=emit
    cutoff=-1
    current=[0]*WIDTH
    cursor=0
    while sentinel and remain>=SLOTS-1:
        if remain==SLOTS-1:
            cutoff=cursor
            break
        while True:
            t=order[cursor]%WIDTH
            current[t]+=1
            cursor+=1
            if current[t]==SLOTS:
                break
        remain-=current[lane]
        current=[0]*WIDTH
    omitted=set(ranks[emit+1:]) if cutoff!=-1 else set()
    expect=[v for j,v in enumerate(order[:K+len(omitted)]) if j not in omitted][:K]
    assert len(expect)==K
    return cutoff,expect


def raw(file):
    with gzip.open(file,"rt") as f:
        logs=[json.loads(x) for x in f]
    assert logs[0]["kind"]=="env" and [x["kind"] for x in logs[-2:]]==["complete","done"]
    assert all(v["hw"]["other"]==0 for v in logs if "hw" in v)
    return logs


def history():
    files=sorted((RAW/"author_orders").glob("40941-*.jsonl.gz"))
    assert len(files)==24
    data=defaultdict(list)
    files+=sorted((RAW/"neighbors").glob("40941-*.jsonl.gz"))
    files+=[HERE/"attempts/neighbors_preflight/40941-3.jsonl.gz"]
    assert len(files)==28
    for path in files:
        values=raw(path)
        q=values[1]
        assert q["pr"]==40941
        inside=[x for x in values if x.get("index")==6]
        if not inside:
            continue
        start,=[x for x in inside if "input_prefix" in x]
        check,=[x for x in inside if x.get("stage")=="initial" and x["kind"]=="check"]
        assert check["guards"] and check["intact"]
        data[q["input_seed"]].append((path.name,start["input_prefix"],check["quality"]))
    assert len(data)==7 and sum(map(len,data.values()))==16
    return data


def prefix(order):
    x=[0]*2048
    for r,j in enumerate(order):
        if j<len(x):
            x[j]=N//2-r
    return sha256(b"x"+struct.pack("<2048f",*x)).hexdigest()


def tables():
    hist=history()
    rawdata=raw(RAW/"topk_guard"/"40941.jsonl.gz")
    with (RAW/"framework_builds.csv").open(encoding="utf8",newline="") as f:
        pairs=[t for t in csv.DictReader(f) if t["pr"]=="40941"]
    assert rawdata[1]["builds"]==pairs and len(pairs)==2
    assert rawdata[-2]["calls"]==71*9
    assert len(rawdata)==71*10+4
    for slot in range(71):
        j=2+10*slot
        t=rawdata[j]
        assert (t["kind"],t["slot"],t["seed"])==("input",slot,4094107649+10000*slot)
        order=t["rank_to_column"]
        assert sorted(order)==list(range(N)) and t["prefix"]==prefix(order)
        old=hist.get(t["seed"],[])
        assert len(old)==(1 if slot<4 else 4 if slot<7 else 0)
        replies={(x["arm"],x["variant"]):x for x in rawdata[j+1:j+10]}
        for mode in MODES:
            cutoff,expected=predicted(order,mode!="minus1")
            pred=[k for k,v in enumerate(expected) if v!=order[k]]
            line=dict(slot=slot,seed=t["seed"],prefix=t["prefix"],arm=mode,previous=len(old),
                      lane=order[TRIGGER]%WIDTH,refill=cutoff,predicted=len(pred),first_prediction=pred[0] if pred else "")
            for name in ARMS:
                q=replies.pop((name,mode))
                assert q["slot"]==slot and q["kind"]=="response" and q["intact"] and q["guards"]
                indices=q["indices"]
                actual=[k for k,v in enumerate(indices) if v!=order[k]]
                assert len(indices)==K and len(actual)==q["unequal_indices"]
                if mode=="original":
                    for _,h,checks in old:
                        assert h==t["prefix"]
                        assert checks[name]["checks"]["a"]["changed"]==len(actual)
                        assert checks[name]["checks"]["y"]["changed"]==q["unequal_values"]
                line[name+"_indices"]=len(actual)
                line[name+"_values"]=q["unequal_values"]
                line[name+"_first"]=actual[0] if actual else ""
                line[name+"_outside"]=int(not q["in_range"])
                line[name+"_input"]=len(q["unequal_to_input"])
                line[name+"_match"]=int(indices==(order[:K] if name=="new" else expected) and
                                         q["in_range"] and not q["unequal_to_input"])
            yield line
        assert not replies


def main():
    rows=list(tables())
    assert len(rows)==213
    with (RAW/"tables/topk_guard.csv").open("w",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=tuple(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for mode in MODES:
        z=[x for x in rows if x["arm"]==mode]
        print(mode,"7 previous, 64 new","rejected",*(sum(x["old_indices"]>0 for x in a) for a in (z[:7],z[7:])),
              "predictions that differed",sum(1-x[k+"_match"] for k in ARMS for x in z))


if __name__=="__main__":
    main()
