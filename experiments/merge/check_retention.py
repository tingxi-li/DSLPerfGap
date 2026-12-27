"""Reconstruct the threshold and aggregate comparisons from first principles.

Run with python3 -I -S experiments/merge/check_retention.py after recheck.py.
Integer products compare geometric means with 1.10. The only shared code
is recheck.py for log access and exact binomial tail ranks.
"""
import csv
from collections import Counter, defaultdict
from fractions import Fraction
from math import prod, isclose
from pathlib import Path
import runpy
from statistics import median

reader=runpy.run_path(str(Path(__file__).with_name("recheck.py")))


def take(q,r):
    rows=reader["log"](q["log"+str(r)])
    record,=[v for (i,j,p),v in rows.items() if i==q["identifier"] and j==q["index"]
             and (q["phase"]=="original" or q["phase"]==p)]
    assert int(record["run"])==r
    return record["samples"]


def fast(ratios):
    return prod(map(Fraction,ratios))<=Fraction(10,11)**len(ratios)


def endpoint(samples,old,k):
    ordered=sorted(x/y for x,y in zip(samples["new"],samples[old],strict=True))
    assert len(ordered)==31 and min(ordered)>0
    return ordered[k-1],ordered[-k]


def verify():
    assert __debug__, "enable assertion checks"
    cases=reader["load"]("workload")
    eligible=defaultdict(list)
    for t in cases:
        if t["in_denominator"]=="1":
            eligible[t["url"]].append(t)
    assert len(eligible)==125 and sum(map(len,eligible.values()))==1533
    path=reader["ROOT"]/"tables"/"retention_changes.csv"
    with path.open() as f:
        records=list(csv.DictReader(f))
    stored={(t["url"],t["method"]):t for t in records}
    assert len(stored)==len(records)
    k0=reader["exact_rank"](31)
    n=sum(t["dev"]=="0" for t in cases)
    n2=sum(t["dev"]=="0" and t["frame"] in "IJKLM" for t in cases)
    k1=reader["joint_rank"](31,4*(n+n2))
    assert (k0,k1,n,n2)==(11,4,2170,832)
    counts=Counter()
    for url,group in eligible.items():
        times=[[take(q,r) for q in group] for r in (0,1,2)]
        screen=times[0]
        speed=[endpoint(z,"old",16)[0] for z in screen]
        sums={k:sum(Fraction(median(z[k])) for z in screen) for k in ("old","new")}
        accept_mean=fast(speed)
        accept_sum=10*sums["old"]>=11*sums["new"]
        clear=max(speed)<=1.20
        flags=dict(mean=accept_mean,sum=accept_sum,mean_guard=accept_mean and clear,sum_guard=accept_sum and clear,
                   maximum=clear,every=fast([max(speed)]))
        for method in ("ordinary","joint","both"):
            if method=="both" and group[0]["frame"] not in "IJKLM":
                continue
            record=stored.pop((url,method))
            assert all(int(record[k])==int(decision) for k,decision in flags.items())
            assert isclose(float(record["mean0"]),float(prod(map(Fraction,speed)))**(-1/len(speed)))
            assert isclose(float(record["sum0"]),float(sums["old"]/sums["new"]))
            assert isclose(float(record["worst0"]),max(speed))
            a=k0 if method=="ordinary" else k1
            lists=[[endpoint(z,key,a) for z in run] for run in times[1:]
                   for key in (("old","aa") if method=="both" else ("old",))]
            guaranteed=all(fast([hi for lo,hi in qs]) for qs in lists)
            assert int(record["geo_supported"])==guaranteed
            lower=min(float(prod(Fraction(hi) for _,hi in qs))**(-1/len(group)) for qs in lists)
            upper=max(float(prod(Fraction(lo) for lo,_ in qs))**(-1/len(group)) for qs in lists)
            assert isclose(float(record["geo_low"]),lower) and isclose(float(record["geo_high"]),upper)
            transposed=list(zip(*lists,strict=True))
            for name,cut in (("gate",1/1.1),("parent",1),("ceiling",1.2)):
                fits=sum(all(hi<=cut for lo,hi in sample) for sample in transposed)
                fails=sum(all(lo>cut for lo,hi in sample) for sample in transposed)
                assert int(record[name+"_supported"])==fits
                assert int(record[name+"_contradicted"])==fails
                tag="supported" if fits==len(group) else "contradicted" if fails else "undecided"
                assert record[name]==tag
            harmful=record["ceiling"]=="contradicted"
            assert (guaranteed and harmful)==bool(int(record["coexist"]))
            assert float(record["L"])==max(min(lo for lo,hi in ts) for ts in transposed)
            assert float(record["U"])==max(max(hi for lo,hi in ts) for ts in transposed)
            counts[method]+=1
            counts[method+"_coexist"]+=int(guaranteed and harmful)
            if method=="ordinary":
                for name,state in flags.items():
                    counts[name]+=int(state)
                    counts[name+"_loss"]+=int(harmful and state)
    assert not stored
    print("Rechecked PR summaries",len(records))
    for k in ("mean","sum","maximum","mean_guard","sum_guard","every"):
        print(k,counts[k],"with confirmed losses",counts[k+"_loss"])
    for k in ("joint","both"):
        print(k,counts[k],"with simultaneous aggregate gain and loss",counts[k+"_coexist"])


if __name__=="__main__":
    verify()
