"""Standard library reader for the published-panel augmentation results.

Requires the two reported timing ledgers, original workload IDs, local
compressed logs and the supplied eligible PR rosters. It does not verify
API history, measurement validity, or transcription of the original sources.
"""
from collections import Counter,defaultdict
import csv
from fractions import Fraction
from functools import lru_cache
import gzip
from itertools import combinations,product
import json
from math import comb,isclose,isfinite,log,exp,prod,factorial
from pathlib import Path
from statistics import geometric_mean as gm,median

HERE=Path(__file__).resolve().parent
RESULTS=HERE/"results"
T=RESULTS/"tables"


def read(name,folder=T):
    with (folder/(name+".csv")).open(newline="",encoding="utf-8") as f:
        return list(csv.DictReader(f))


def same(a,b):
    assert isclose(float(a),float(b),rel_tol=1e-12,abs_tol=1e-12),(a,b)


def key(r):
    return int(r["pr"]),int(r["index"])


@lru_cache(maxsize=6)
def times(name,phase):
    out={}
    with gzip.open(RESULTS/name,"rt") as f:
        for line in f:
            t=json.loads(line)
            if t["kind"]=="time" and phase==t["phase"]:
                assert key(t) not in out
                out[key(t)]=t
    assert t["kind"]=="done"
    return out


def sources():
    ranks=range(32)
    assert max(k for k in ranks if 20*13180*sum(comb(31,j) for j in range(k))<=2**31)==4
    assert min(k for k in ranks if 40*sum(comb(31,j)*k**j*(31-k)**(31-j) for j in range(16,32))>=31**31)==11
    numbers=defaultdict(lambda:defaultdict(lambda:defaultdict(list)))
    held=defaultdict(set)
    logfiles={}
    roster=set()
    for r in read("review_panels"):
        if r["both"]=="1":
            roster.add(int(r["pr"]))
    assert len(roster)==9
    for r in read("review_pairs",HERE):
        p,i=key(r)
        if p in roster:
            numbers[p][r["device"]][i].append(float(r["speedup"]))
    for t in read("workload_index"):
        if t["frame"] not in "IJKLM" or int(t["pr"]) not in roster:
            continue
        p,i=key(t)
        filenames=tuple(t[f"log{r}"] for r in range(3))
        assert logfiles.setdefault(p,filenames)==filenames
        if t["dev"]=="0":
            held[p].add(i)
    fw={int(t["pr"]) for t in read("fw_published_panels") if t["paired"]=="1"}
    assert len(fw)==8 and not fw&roster
    ratios={(int(t["pr"]),int(t["public"])):float(Fraction(t["old"])/Fraction(t["new"]))
            for t in read("fw_public_numbers",HERE)}
    for t in read("framework_grid",HERE):
        p,i=key(t)
        if p not in fw:
            continue
        if t["public"]!="0":
            numbers[p]["reported"][i].append(ratios[p,int(t["public"])])
        if t["dev"]=="0" and t["core"]=="1":
            held[p].add(i)
    for name in sorted((RESULTS/"framework").glob("*-0.jsonl.gz")):
        for p in {j for j,_ in times(name.relative_to(RESULTS),"graph")}&fw:
            assert p not in logfiles
            logfiles[p]=tuple(f"framework/{name.name.rsplit('-',1)[0]}-{r}.jsonl.gz" for r in range(3))
    assert set(held)==set(numbers)==set(logfiles)==fw|roster
    for p in sorted(held):
        panels=numbers[p]
        base=set(next(iter(panels.values())))
        assert len(held[p])==16 and not base&held[p]
        for v in panels.values():
            assert set(v)==base
            speeds=[gm(seq) for seq in v.values()]
            assert gm(speeds)>=1.10 and min(speeds)>=1/1.20
        ids=sorted(base)+sorted(held[p])
        phase="direct" if p==10441 else "graph"
        logs=[]
        for r,name in enumerate(logfiles[p]):
            table=times(name,phase)
            arr=[]
            for i in ids:
                t=table[p,i]
                assert t["run"]==r and len(t["order"])==31
                a=t["samples"]
                assert all(sorted(u)==sorted(a) for u in t["order"])
                for k in ("old","new","aa"):
                    assert len(a[k])==31 and all(x>0 and isfinite(x) for x in a[k])
                arr.append(a)
            logs.append(arr)
        yield p,len(base),ids,logs


def smallest(a,b,n):
    # Return the least gain achievable, dropping or adding only eligible rows.
    left=list(map(Fraction,a))
    right=list(map(Fraction,b))
    def margin(g):
        v=[x-g*y for x,y in zip(left,right,strict=True)]
        return sum(v[:n])+sum(min(0,x) for x in v[n:])
    guess=sum(left)/sum(right)
    for _ in range(20):
        if margin(guess)==0:
            return float(guess),int(margin(Fraction(11,10))>=0)
        chosen=[i for i,(x,y) in enumerate(zip(left,right)) if i<n or x<guess*y]
        guess=sum(left[i] for i in chosen)/sum(right[i] for i in chosen)
    raise ArithmeticError("minimum ratio did not converge")


def first(p,n,logs,loss,summary,totals,curves):
    x=[median(t["old"]) for t in logs]
    y=[median(t["new"]) for t in logs]
    r=[median(b/a for a,b in zip(t["old"],t["new"])) for t in logs]
    assert 1/gm(r[:n])>=1.1 and max(r[:n])<=1.2
    same(summary["speed0"],1/gm(r[:n]))
    same(totals["original"],sum(x[:n])/sum(y[:n]))
    w=max(range(n,n+16),key=lambda i:r[i])
    same(summary["one"],1/gm(r[:n]+[r[w]]))
    same(totals["geo_one"],(sum(x[:n])+x[w])/(sum(y[:n])+y[w]))
    label={i for i in range(n,n+16) if loss[i]}
    common=[i for i in label if r[i]>1.2]
    assert int(summary["losses"])==len(label) and int(summary["joint"])==len(common)
    # Independently enumerate by cardinality. Work in logs for locating
    # the minimum geometric speed and exact integer units for total time.
    unit=max(v.as_integer_ratio()[1] for v in x+y)
    gap=[10*int(a*unit)-11*int(b*unit) for a,b in zip(x,y)]
    energy=[log(t*1.1) for t in r]
    fixed=sum(energy[:n])
    initial=sum(gap[:n])
    minima=[]
    reject={"G":set(),"T":{0} if initial<0 else set()}
    for k in range(1,17):
        q=curves[p,k]
        hits=Counter()
        high=float("-inf")
        for seq in combinations(range(n,n+16),k):
            signed=fixed+sum(map(energy.__getitem__,seq))
            assert abs(signed)>1e-11
            high=max(high,signed)
            signal=any(i in label and r[i]>1.20 for i in seq)
            m=signed>0
            g=initial+sum(map(gap.__getitem__,seq))<0
            if m or g:
                mask=sum(1<<(i-n) for i in seq)
                if m:
                    reject["G"].add(mask)
                if g:
                    reject["T"].add(mask)
            hits["mean_reject"]+=m
            hits["sum_reject"]+=g
            hits["mean_miss"]+=signal and not m
            hits["sum_miss"]+=signal and not g
            hits["both_miss"]+=signal and not g and not m
        for key,count in hits.items():
            assert int(q[key])==count,(key,p,k,q[key],count)
        minima.append(1.1*exp(-high/(n+k)))
    same(summary["minimum"],min(minima))
    assert int(summary["always"])==(min(minima)>=1.10)
    z,all_pass=smallest(x,y,n)
    same(totals["screen_min"],z)
    assert int(totals["screen_always"])==all_pass
    return reject,common


def hit_orders(incoming):
    """Count affected orders by the last element, including possible earlier hits."""
    if not incoming:
        return [0]*16
    paths=[0]*(1<<16)
    count=[0]*17
    for s in range(1,1<<16):
        k=s.bit_count()
        # If the last edge qualifies, every preceding order counts.
        ending=incoming.get(s,0)
        z=ending.bit_count()*factorial(k-1)
        rest=s^ending
        while rest:
            bit=rest&-rest
            z+=paths[s-bit]
            rest-=bit
        paths[s]=z
        count[k]+=z
    return [(count[k+1]-(16-k)*count[k])*factorial(15-k) for k in range(16)]


def records(name):
    return {(int(t["pr"]),t["metric"],t["rule"],int(t["k"]) if name=="steps" else None):t
            for t in read("add_one_"+name)}


def additions(p,n,ids,logs,review,strict,ledgers):
    summary,detail,examples=ledgers
    rejected,alarm=review
    loss=sum(1<<(i-n) for i in alarm)
    robust=sum(1<<(i-n) for i in alarm if strict[i])
    ranks={}
    for r,b in [(0,"old"),*product((1,2),("old","aa"))]:
        q=logs[r]
        ranks[r,b]=[(sorted(t[b]),sorted(t["new"]),sorted(y/x for x,y in zip(t[b],t["new"]))) for t in q]

    def indices(s):
        return list(range(n))+[n+j for j in range(16) if s&(1<<j)]

    for metric,reject in rejected.items():
        @lru_cache(None)
        def test(s,after):
            seq=indices(s)

            def readout(data,i):
                # Validate decisions away from floating-point ties.
                if metric=="G":
                    ratios=[data[t][2][i] for t in seq]
                    factor=1/gm(ratios)
                    valid=(factor>=1.1 if abs(factor-1.1)>1e-11 else
                           prod(Fraction(v) for v in ratios)<=Fraction(10,11)**len(seq))
                else:
                    x=[data[t][0][30-i] for t in seq]
                    y=[data[t][1][i] for t in seq]
                    factor=sum(x)/sum(y)
                    valid=(factor>=1.1 if abs(factor-1.1)>1e-11 else
                           sum(map(Fraction,x))*10>=11*sum(map(Fraction,y)))
                return factor,valid
            extreme=min if after else max
            screens=readout(ranks[0,"old"],15)
            assert screens[1]==after
            estimates=[readout(v,15) for r,v in ranks.items() if r[0]]
            bounds=[readout(v,27 if after else 3) for r,v in ranks.items() if r[0]]
            return ([screens[0],extreme(v for v,_ in estimates),extreme(v for v,_ in bounds)],
                    all(y==after for _,y in estimates),all(y==after for _,y in bounds))

        flow=[Counter() for _ in range(17)]
        by_rule={name:defaultdict(int) for name in ("screen","repeated","simultaneous")}
        for s in reject:
            k=s.bit_count()
            row=flow[k]
            row["out"]+=16-k
            row["in"]+=k
            if s&loss:
                row["retained_fail"]+=16-k
            # Only starts from a rejection can lead to a newly passing set.
            for j in range(16):
                bit=1<<j
                if bit&s or (s|bit) in reject:
                    continue
                row["add_pass"]+=1
                dest=s|bit
                if not s&loss:
                    continue
                by_rule["screen"][dest]|=bit
                a,b=test(s,False),test(dest,True)
                if a[1] and b[1]:
                    by_rule["repeated"][dest]|=bit
                    if a[2] and b[2] and robust&s:
                        by_rule["simultaneous"][dest]|=bit
        for rule,incoming in by_rule.items():
            events=Counter()
            first=hit_orders(incoming)
            early=None
            for post,ends in incoming.items():
                events[post.bit_count()-1]+=ends.bit_count()
                for j in range(16):
                    if ends&(1<<j):
                        s=post-(1<<j)
                        w=(s.bit_count(),indices(s),j,s,post)
                        if early is None or w<early:
                            early=w
            main=summary.pop((p,metric,rule,None))
            assert int(main["original"])==(0 not in reject)
            assert int(main["hit_orders"])==sum(first) and int(main["orders"])==factorial(16)
            assert int(main["events"])==sum(events.values())
            same(main["prob"],sum(first)/factorial(16))
            assert main["earliest"]==(str(early[0]) if early else "")
            total=Counter()
            for k,c in enumerate(flow[:-1]):
                t=detail.pop((p,metric,rule,k))
                pairs=comb(16,k)*(16-k)
                a=flow[k+1]["in"]-c["out"]+c["add_pass"]
                marked=pairs-(comb(16-loss.bit_count(),k)*(16-k))
                assert all(int(t[name])==v for name,v in dict(add_reject=a,add_pass=c["add_pass"],
                    retained=marked,retained_fail=c["retained_fail"],events=events[k],edges=pairs,
                    first_orders=first[k]).items())
                same(t["adjacent"],events[k]/pairs)
                same(t["first_prob"],first[k]/factorial(16))
                total.update(add_reject=a,add_pass=c["add_pass"])
            assert all(int(main[key])==value for key,value in total.items())
            if early:
                k,ix,j,s,post=early
                t=examples.pop((p,metric,rule,None))
                assert int(t["k"])==k and int(t["added"])==ids[n+j]
                assert t["before_ids"]=="|".join(str(ids[i]) for i in ix[n:])
                positive=robust if rule=="simultaneous" else loss
                assert t["signal_ids"]=="|".join(str(ids[i]) for i in ix[n:] if positive&(1<<(i-n)))
                for a,y in (("before",test(s,False)),("after",test(post,True))):
                    for suffix,value in zip(("","_repeat","_limit"),y[0],strict=True):
                        same(t[a+suffix],value)


def verify():
    summaries={int(t["pr"]):t for t in read("augment_panels")}
    totals={int(t["pr"]):t for t in read("augment_sum_panels")}
    curves={(int(t["pr"]),int(t["k"])):t for t in read("augment_sum_tests")}
    count=0
    ledgers=[records(tag) for tag in ("panels","steps","examples")]
    assert len(ledgers[0])==102 and len(ledgers[1])==1632
    for p,n,ids,logs in sources():
        q=summaries.pop(p)
        s=totals.pop(p)
        loss=[True]*len(ids)
        strict=loss.copy()
        geo,amount=[],[]
        for run,name in product((1,2),("old","aa")):
            x,y,prices=[],[],[]
            for j,t in enumerate(logs[run]):
                z=sorted(b/a for a,b in zip(t[name],t["new"]))
                if name=="old":
                    loss[j] &= z[10]>1.20
                strict[j] &= z[3]>1.20
                x.append(sorted(t[name])[3])
                y.append(sorted(t["new"])[-4])
                prices.append(z[-4])
            amount.append(smallest(x,y,n)[0])
            # A direct comparison with 1.10 includes only adverse factors.
            z=[t*1.1 for t in prices]
            adverse=prod(z[:n])*prod(max(1,t) for t in z[n:])
            worst=min(1/gm(prices[:n]+sorted(prices[n:],reverse=True)[:k]) for k in range(17))
            assert (adverse<=1)==(worst>=1.1)
            geo.append(worst)
        same(q["lower"],min(geo))
        same(s["strict_min"],min(amount))
        assert int(s["strict_both"])==(min(geo+amount)>=1.1 and any(strict[n:]))
        review=first(p,n,logs[0],loss,q,s,curves)
        additions(p,n,ids,logs,review,strict,ledgers)
        count+=len(ids)
    assert not summaries and not totals and count==443 and not any(ledgers)
    print('Adjacent extensions and first-transition counts verified for 17 panels and 2 scores')
    print("17 original panels and 17 x 65,535 nonempty augmentations reproduced from",count,"local inputs")


if __name__=="__main__":
    if not __debug__:
        raise SystemExit("Do not use -O for verification.")
    verify()
