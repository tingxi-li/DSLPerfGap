"""Independent list-by-list emulator for the untimed #40941 audit. Standard library only."""
import csv
import gzip
from heapq import heappush,heappop
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parent/"results"


def windows(order,recognized):
    by_thread=[[] for i in range(256)]
    for rank,id_ in enumerate(order):
        by_thread[id_%256].append(rank)
    emitted=[]
    closure=-1
    while len(emitted)<5000:
        queue=[]
        used=[0]*256
        for t,queue_t in enumerate(by_thread):
            if queue_t:
                heappush(queue,(queue_t[0],t))
            if recognized and len(queue_t)>=5 and queue_t[4]==3334:
                # Once closed, the list can retain these five and cannot add any.
                if closure<0:
                    closure=len(emitted)
                del queue_t[5:]
        while len(emitted)<5000:
            r,t=heappop(queue)
            assert r==by_thread[t][0]
            emitted.append(order[r])
            by_thread[t].pop(0)
            used[t]+=1
            if used[t]==5:
                break
            if by_thread[t]:
                heappush(queue,(by_thread[t][0],t))
    return emitted,closure


def main():
    with (ROOT/"tables/topk_guard.csv").open(newline="",encoding="utf8") as f:
        records={(int(t["slot"]),t["arm"]):t for t in csv.DictReader(f)}
    assert len(records)==213
    with gzip.open(ROOT/"topk_guard/40941.jsonl.gz","rt") as f:
        data=[json.loads(t) for t in f]
    assert data[0]["kind"]=="env" and data[-1]["kind"]=="done"
    assert not any(t["kind"]=="time" for t in data)
    for i in range(71):
        state=data[2+10*i]
        assert state["slot"]==i and state["kind"]=="input"
        x=state["rank_to_column"]
        target,closed=windows(x,True)
        responses=data[3+10*i:12+10*i]
        for variant in ("original","minus1","minus2"):
            v=records.pop((i,variant))
            guess=target if variant!="minus1" else x[:5000]
            assert int(v["refill"])==(closed if variant!="minus1" else -1)
            counts=sum(i!=j for i,j in zip(guess,x[:5000],strict=True))
            assert int(v["predicted"])==counts
            for name in ("old","aa","new"):
                y,=[r for r in responses if (r["variant"],r["arm"])==(variant,name)]
                ids=y["indices"]
                observed=sum(i!=j for i,j in zip(ids,x[:5000],strict=True))
                assert observed==int(v[name+"_indices"])
                assert y["unequal_values"]==int(v[name+"_values"])
                if not y["unequal_to_input"] and y["in_range"]:
                    assert observed==y["unequal_values"]
                expect=guess if name!="new" else x[:5000]
                ok=ids==expect and y["in_range"] and not y["unequal_to_input"]
                assert int(ok)==int(v[name+"_match"])
    assert not records
    print("Reconstructed 71 permutations, 213 variants and 639 untimed calls with independent lists")


if __name__=="__main__":
    main()
