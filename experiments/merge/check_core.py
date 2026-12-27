"""Independent checks of the operator controls and language-model results.

No framework, GPU, local analysis package, NumPy or network. This reads
recorded timings, pass flags and traces. It cannot re-run the kernels.
"""
import csv
import gzip
import json
from collections import defaultdict
from itertools import product
from math import ceil,isclose,isfinite
from pathlib import Path
from statistics import mean,median

ROOT=Path(__file__).resolve().parent/"results"


def rows(name):
    with (ROOT/"tables"/(name+".csv")).open(newline="") as source:
        return list(csv.DictReader(source))


def logs(prefix,pr):
    for i in range(3):
        with gzip.open(ROOT/(prefix+f"-{i}.jsonl.gz"),"rt") as f:
            d=list(map(json.loads,f))
        assert d[0]["kind"]=="env" and "A100" in d[0]["gpu"] and d[-1]["kind"]=="done"
        assert not any(t.get("smoke") for t in d)
        for v in d:
            if v["kind"] in ("time","check","trace"):
                assert v["run"]==i and v["pr"]==pr
                yield v


def equal(row,**obs):
    for k,x in obs.items():
        if isinstance(x,str):
            assert row[k]==x,(k,x,row[k])
        else:
            assert isclose(float(row[k]),x,rel_tol=2.e-11,abs_tol=2.e-11),(k,x,row[k])


def seq(t,n):
    s=t["samples"]
    assert len(t["order"])==n and t["inner"]==1
    assert all(sorted(q)==sorted(s) for q in t["order"])
    assert all(len(v)==n and all(a>0 and isfinite(a) for a in v) for v in s.values())
    return s


def ratios(x,y):
    return [a/b for a,b in zip(y,x,strict=True)]


def increments(x,y):
    return [a-b for a,b in zip(y,x,strict=True)]


def product_(s,k):
    if "*" not in k:
        return s[k]
    a,b=k.split("*")
    return [u*v for u,v in zip(s[a],s[b],strict=True)]


def timing(blocks,base,arm,combine):
    a=[product_(blocks[i],base) for i in range(3)]
    b=[product_(blocks[i],arm) for i in range(3)]
    ratios_=[sorted(ratios(old,new)) for old,new in zip(a,b)]
    assert all(len(r)==31 for r in ratios_)
    lo=min(r[10] for r in ratios_[1:])
    hi=max(r[-11] for r in ratios_[1:])
    raw=[v[15] for v in ratios_]
    d=[median(increments(u,v)) for u,v in zip(a,b)]
    start=0 if combine is median else 1
    fields=dict(ratio=combine(raw[start:]),valid=1,**{f"ratio{r}":v for r,v in enumerate(raw)})
    if "*" not in base:
        fields.update(old_us=combine(map(median,a[start:])),new_us=combine(map(median,b[start:])),
                      delta=combine(d[start:]))
    return lo,hi,fields


def norm():
    times=defaultdict(dict)
    checks={}
    attrs=("boundary","length","width","shift","per_group")
    for x in logs("group/group",1112):
        if "boundary" not in x:
            continue
        k=tuple(str(x[a]) for a in attrs)
        i=x["run"]
        if x["kind"]=="check":
            code=x["launch"]
            expect=x["boundary"]*(1+int(x["shift"]==1))
            if x["arm"].endswith("_large"):
                expect=x["boundary"]*2
            if x["arm"].endswith("_small"):
                expect=x["boundary"]
            assert x["passed"] and code["block"]==expect and code["warps"]==4
            assert (k,i,x["arm"]) not in checks
            checks[k,i,x["arm"]]=code
        if x["kind"]=="time":
            t=times[k,x["prep"]]
            assert i not in t
            t[i]=seq(x,31)
    assert len(times)==120 and len(checks)==60*11*3
    seen=set()
    for t in rows("group_factorial"):
        k=tuple(t[a] for a in attrs)
        a,b=t["baseline"],t["arm"]
        key=(k,t["prep"],a,b)
        assert key not in seen
        seen.add(key)
        if "*" not in b:
            for i in range(3):
                assert int(t["block"])==checks[k,i,b]["block"]
        lo,hi,obs=timing(times[k,t["prep"]],a,b,median)
        equal(t,**obs,lower=lo,upper=hi,harmed=int(lo>1.20),gain=int(hi<1/1.10))
    assert len(seen)==2520
    print("GroupNorm",len(seen),"effects at 60 shapes and two input preparations")


def mixed():
    times=defaultdict(dict)
    checks={}
    vals={}
    def array(t):
        return ",".join(map(str,t))
    for x in logs("kv_history/mixed",16828):
        k=(array(x["totals"]),array(x["lengths"]),str(x["heads"]),x["phase"])
        i=x["run"]
        if x["kind"]=="check":
            assert x["passed"] and (k,i,x["arm"]) not in checks
            checks[k,i,x["arm"]]=True
            if x["phase"]=="combined" and x["arm"] in ("old","new"):
                assert x["parent_exact"]
                vals[k,i,x["arm"]]=x["reference"]["rel_l2"]
        if x["kind"]=="time":
            z=times[k,x["prep"]]
            assert i not in z
            z[i]=seq(x,31)
    assert len(times)==96 and len(checks)==960 and len(vals)==96
    assert max(vals.values())<=.005
    assert sum(v>.002 for v in vals.values())==86
    omitted={k for (k,i,a),v in vals.items() if v>.002}
    assert len(omitted)==16
    seen=set()
    for t in rows("kv_mixed_summary"):
        k=tuple(t[a] for a in ("cache","query","heads","phase"))
        a,b=t["baseline"],t["arm"]
        key=(k,t["prep"],a,b)
        assert key not in seen
        seen.add(key)
        assert all(checks[k,i,v] for i in range(3) for v in (a,b))
        lo,hi,obs=timing(times[k,t["prep"]],a,b,mean)
        equal(t,**obs,low=lo,high=hi,harm20=int(lo>1.20),gain10=int(hi<1/1.10))
    assert len(seen)==768
    print("Attention",len(seen),"mixed effects and 96 original reference checks")


# All equally weighted six-request resamples, reduced to the two central
# indices. Executed once here instead of enumerating each trial anew.
RANKS=[sorted(x)[2:4] for x in product(range(6),repeat=6)]


def six(values):
    a=sorted(values)
    assert len(a)==6
    bootstrap=sorted((a[i]+a[j])/2 for i,j in RANKS)
    return bootstrap[ceil(len(RANKS)/40)-1],bootstrap[ceil(39*len(RANKS)/40)-1]


def profile(timings,intervention,full):
    ratios_=defaultdict(list)
    diff=defaultdict(list)
    for key,s in timings.items():
        r,j=key
        def compare(a,b):
            ratios_[a,b,r].append(median(ratios(s[a],s[b])))
            diff[a,b,r].append(median(increments(s[a],s[b])))
        compare("old",intervention)
        if "aa" in s:
            compare("aa",intervention)
            compare("old","aa")
    assert sorted(timings)==list(product(range(3),range(6)))
    observed=[]
    ends=[]
    for r in (1,2):
        observed.append(median(ratios_["old",intervention,r]))
        bases=["old"]
        if ("old","aa",r) in ratios_:
            bases.append("aa")
            duplicate=median(ratios_["old","aa",r])
            if full:
                assert abs(duplicate-1)<.01
            else:
                assert (1/1.05<=duplicate<=1.05 or abs(median(diff["old","aa",r]))<2)
        else:
            assert not full
        for a in bases:
            ends.append(six(ratios_[a,intervention,r]))
    lo=min(q[0] for q in ends)
    hi=max(q[1] for q in ends)
    low,high=(.99,1.01) if full else (1/1.10,1.2)
    state="faster" if hi<low else "slower" if lo>high else "other"
    if full and state=="other":
        state="inside" if low<=lo<=hi<=high else "unresolved"
    return mean(observed),lo,hi,state


def language(attention):
    ref="kv_history" if attention else "lm_scope"
    prefix=ref+("/q25_3" if attention else "/29512-q25_3")
    one,all_=("first1","new") if attention else ("middle","all")
    local="update" if attention else "op"
    pos=0 if attention else 18
    pr=16828 if attention else 29512
    spec=("length","chunk") if attention else ("path","batch","tokens")
    times=defaultdict(dict)
    flags={}
    plans=set()
    for x in logs(prefix,pr):
        k=tuple(str(x[j]) for j in spec)
        i=x["run"]
        assert x["model"]=="q25_3"
        if x["kind"]=="trace":
            assert x["layers"]==36 and (i,k) not in plans
            plans.add((i,k))
            if attention:
                switch=x["plan"]
                assert switch[one]==["new"]+["old"]*35 and switch[all_]==["new"]*36
                assert switch["aa"]==switch["old"]==["old"]*36
            else:
                switch=x["plans"]
                assert switch[one]=={"18":"new"} and switch[all_]=={str(j):"new" for j in range(36)}
                assert switch["aa"]==switch["old"]=={}
            continue
        p=x["phase"]
        if p not in ("full",local) or (attention and p==local and x["layer"]!=0):
            continue
        j=x["request"]
        if x["kind"]=="time" and (p=="full" or x["prep"]=="evict"):
            g=times[k,p]
            assert (i,j) not in g
            g[i,j]=seq(x,11 if p=="full" else 21)
        if x["kind"]=="check":
            key=(k,p,i,j,x["arm"])
            assert key not in flags
            flags[key]=x["passed"]
    assert len(plans)==18 and len(times)==12
    index={}
    for row in rows("transfer_settings"):
        if row["study"]==ref and row["model"]=="q25_3" and row["pr"]==str(pr):
            key=tuple(row[j] for j in spec)
            assert key not in index
            index[key]=row
    assert len(index)==6
    for k,t in sorted(index.items()):
        equal(t,status="eligible",site=pos,n=36,single_arm=one,full_arm=all_)
        for mode,a,p in (("local","new",local),("one",one,"full"),("full",all_,"full")):
            events=times[k,p]
            for (r,j),s in events.items():
                for key in ("old",a,*(["aa"] if "aa" in s else [])):
                    assert flags[k,p,r,j,key]
            est,lo,hi,flag=profile(events,a,p=="full")
            equal(t,**{mode+"_ratio":est,mode+"_lo":lo,mode+"_hi":hi,mode:flag})
        if k in (("2048","1"),("2048","2"),("decode","1","1")):
            print(pr,*k,*(f"{100*(float(t[n+'_ratio'])-1):+.2f}% {t[n]}" for n in ("local","one","full")))


if __name__=="__main__":
    if not __debug__:
        raise SystemExit("Do not use -O for these checks.")
    norm()
    mixed()
    language(False)
    language(True)
