"""Independent standard-library replay. Run python3 -I -S without optimization.

Uses the *other* standard-library checker for uniform permutations and
stopping costs only. Does not import any measurement or analysis module.
"""
from collections import Counter,defaultdict
import csv
from fractions import Fraction as F
import gzip
from hashlib import sha256
import json
from math import comb,prod,isclose
from pathlib import Path
from random import Random
from runpy import run_path
from statistics import median

HERE=Path(__file__).resolve().parent
DATA=HERE/"results"
PRS=(1675,1676,1769,1846,1853,1854)
MODES=("graph","packed","eager")
CHECK=run_path(str(HERE/"check_neighbors.py"),run_name="other_audit")
ARMS=("aa","new","old")


def read(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def rows(key):
    return read(DATA/"tables"/f"light_{key}.csv")


def index(t):
    return int(t["pr"]),int(t["index"])


def confirm(a,b):
    assert isclose(float(a),float(b),rel_tol=1e-11,abs_tol=1e-10),(a,b)


def source(name,h):
    candidates=[HERE/name,HERE.parent/"pilot"/name,*(HERE/"provenance").glob("*/"+name)]
    assert any(f.is_file() and sha256(f.read_bytes()).hexdigest()==h for f in candidates),name


def fixed():
    for line in (HERE/"light_protocol.sha256").read_text().splitlines():
        h,name=line.split()
        source(name,h)
    mass=[sum(comb(31,j) for j in range(k)) for k in (4,5)]
    assert mass[0]*20*19584<=2**31<mass[1]*20*19584
    freq=[sum(comb(31,j)*i**j*(31-i)**(31-j) for j in range(16,32)) for i in range(1,32)]
    assert [1+sum(40*k<target*31**31 for k in freq) for target in (1,39)]==[11,21]
    grid={index(t):t for t in read(HERE/"light_grid.csv")}
    public={index(t):t for t in read(HERE/"light_origins.csv")}
    assert len(grid)==408 and len(public)==17
    assert {k for k,t in grid.items() if t["source"]=="public"}==set(public)
    links={}
    for x in read(HERE/"light_edits.csv"):
        p,i=index(x)
        assert (p,i) in public
        if x["status"]!="test":
            continue
        j=int(x["target"])
        assert (p,j) not in public
        a,b=[json.loads(grid[p,n]["params"]) for n in (i,j)]
        assert [k for k in a if a[k]!=b[k]]==[x["axis"]]
        assert str(a[x["axis"]])==x["start"] and str(b[x["axis"]])==x["value"]
        links[p,i,j]=x["axis"]
    assert {(p,j) for p,i,j in links}==set(grid)-set(public)
    return grid,public,links


def event(t,p):
    n=(16 if p in (1853,1854) else 10) if t["phase"]=="packed" else 1
    assert t.get("pack",1)==n and t["inner"]==1 and len(t["order"])==31
    assert t["prep"]=={"eager":"sync","graph":"evict","packed":"repeat"}[t["phase"]]
    assert all(tuple(sorted(plan))==ARMS for plan in t["order"])
    arms={a:[F(str(y))/n for y in x] for a,x in t["samples"].items()}
    assert all(len(x)==31 and min(x)>0 for x in arms.values())
    result={}
    for a,b in (("old","aa"),("old","new"),("aa","new")):
        rates=sorted(v/u for u,v in zip(arms[a],arms[b]))
        gaps=sorted(v-u for u,v in zip(arms[a],arms[b]))
        result[a,b]=(rates,gaps)
    return result


def load(grid,public):
    sample={}
    replay={}
    costs={}
    clocks=Counter()
    manifests=read(HERE/"light_sources.csv")
    files=0
    for p in PRS:
        for r in (0,1,2,3):
            loc=DATA/"light" if r<3 else HERE/"attempts/light_preflight"
            with gzip.open(loc/f"{p}-{r}.jsonl.gz","rt") as f:
                events=[json.loads(x) for x in f]
            assert events[0]["kind"]=="env" and events[-1]["kind"]=="done"
            assert events[1]["sources"]==[x for x in manifests if int(x["pr"])==p]
            seed=1910027+100000*p+10007*r
            assert events[0]["seed"]==seed and events[1]["input_seed"]==100000*p+10000*r+3917
            seq=sorted(j for a,j in grid if a==p)
            Random(seed).shuffle(seq)
            assert events[1]["indices"]==seq and events[1]["smoke"]==(r==3)
            failed=set(events[-2]["failures"])
            assert not r==3 or not failed
            files+=1
            groups=defaultdict(list)
            for t in events:
                if "hw" in t:
                    hw=t["hw"]
                    clocks[hw["sm"],hw["mem"]]+=1
                    assert hw["other"]==0
                if "pos" in t:
                    assert t["pr"]==p and t["run"]==r and seq[t["pos"]]==t["index"]
                    groups[t["index"]].append(t)
            assert set(groups)==set(seq)
            for i,part in groups.items():
                assert {k:str(v) for k,v in part[0]["q"].items()}==grid[p,i]
                assert part[-1]["kind"]=="close_input" and part[-1]["ok"]==(i not in failed)
                if r==0:
                    costs[p,i]=part[-1]["cost"]
                checks=[x for x in part if x["kind"]=="check"]
                if i not in failed:
                    assert len(checks)==6 and all(x["intact"] and x["valid"] for x in checks)
                    assert all(all(x["tests"][a]["valid"] for a in ARMS) for x in checks)
                times=[x for x in part if x["kind"]=="time"]
                matched=[x for x in part if x["kind"]=="published"]
                if r==3:
                    assert not times and not matched
                    continue
                for mode in MODES:
                    k=p,i,mode,r
                    if i in failed:
                        sample[k]=None
                    else:
                        one,=[x for x in times if x["phase"]==mode]
                        sample[k]=event(one,p)
                if matched:
                    assert (p,i) in public and r==0 and p not in (1769,1846)
                    m,=matched
                    assert m["replays"]==50
                    def agg(a):
                        values=m["samples"][a]
                        if p in (1675,1676):
                            assert m["pack"]==10 and len(values)==14
                            return (median(values[:7])+median(values[7:]))/2
                        assert m["pack"]==16 and len(values)==11
                        return median(values)
                    replay[p,i]=agg("old")/agg("new")
    assert len(sample)==3672 and len(replay)==13
    print("Validated",files,"process logs including preflight, clocks",dict(clocks))
    return sample,costs,replay


def decision(seq):
    alarm=bool(seq[0]) and seq[0]["old","new"][0][15]>F(6,5)
    result=dict(loss=0,gain=0,plus2=0,joint_gain=0,joint_loss=0,joint_plus2=0,
                alarm=int(alarm),located=0,stable=0,valid=int(all(seq)))
    if not all(seq):
        return result
    refs=[]
    clean=True
    for proc in seq[1:]:
        a,b=proc["old","aa"]
        clean &= F(20,21)<=a[15]<=F(21,20) or abs(b[15])<2
        refs.extend(proc[x,"new"] for x in ("aa","old"))
    result["stable"]=int(clean)
    for pre,k in (("",10),("joint_",3)):
        result[pre+"loss"]=int(clean and all(v[k]>F(6,5) for v,_ in refs))
        result[pre+"gain"]=int(clean and all(v[-k-1]<F(10,11) for v,_ in refs))
        result[pre+"plus2"]=int(result[pre+"loss"] and all(g[k]>2 for _,g in refs))
    result.update(ratio=median(x["old","new"][0][15] for x in seq),
                  delta=median(x["old","new"][1][15] for x in seq),located=int(alarm)*result["loss"])
    return result


def gate(ratios):
    return int(all(ratios) and prod(ratios)<=F(10,11)**len(ratios) and max(ratios)<=F(6,5))


def transfer(grid,public,links,sample,costs,replay):
    result={}
    for t in rows("inputs"):
        p,i=index(t)
        m=t["phase"]
        given=[sample[p,i,m,j] for j in range(3)]
        y=decision(given)
        for run,x in enumerate(given):
            if x:
                confirm(t[f"aa{run}"],x["old","aa"][0][15])
        for name,v in y.items():
            confirm(t[name],v)
        confirm(t["cost"],costs[p,i])
        result[p,i,m]=y
    assert len(result)==1224
    for u in rows("public"):
        k=index(u)
        t=public[k]
        confirm(u["printed"],F(t["before_us"])/F(t["after_us"]))
        if k in replay:
            confirm(u["author_speed"],replay[k])
        else:
            assert not u["author_speed"]
    admission={}
    for p in PRS:
        origins=[i for a,i in public if a==p]
        printed=gate([F(public[p,i]["after_us"])/F(public[p,i]["before_us"]) for i in origins])
        for m in MODES:
            def test(r,ref):
                seq=[sample[p,i,m,r] for i in origins]
                return gate([t[ref,"new"][0][15] if t else 0 for t in seq])
            local=test(0,"old")
            if m=="graph":
                admission[p]=local*printed
            x,=[t for t in rows("panels") if int(t["pr"])==p and t["phase"]==m]
            assert int(x["admit"])==local*printed and admission[p]==int(x["primary_admission"])
            assert int(x["repeat"])==int(printed and all(test(r,a) for r in range(3) for a in ("old","aa")))
            for label in ("loss","gain","joint_loss","joint_gain","plus2","valid","located"):
                y=sum(result[p,i,m][label] for a,i in grid if p==a and i not in origins)
                assert y==int(x[label])
    matched=set()
    for t in rows("links"):
        p,i,j,m=int(t["pr"]),int(t["origin"]),int(t["target"]),t["phase"]
        assert links[p,i,j]==t["axis"]
        u,v=result[p,i,m],result[p,j,m]
        x=public[p,i]
        source_ok=F(x["before_us"])>=F(x["after_us"])*F(11,10)
        assert int(t["reversal"])==source_ok*u["gain"]*v["loss"]
        assert int(t["joint"])==source_ok*u["joint_gain"]*v["joint_loss"]
        matched.add((p,i,j,m))
    assert len(matched)==3*len(links)
    for t in rows("modes"):
        p,i=index(t)
        a,b=[result[p,i,t[label]] for label in ("first","second")]
        assert int(t["reversed"])==a["gain"]*b["loss"]+a["loss"]*b["gain"]
    print("Rebuilt",len(result),"labels and",len(matched),"direct links. Gates",admission)
    return result,admission


def budget(grid,public,costs,labels,gate):
    orders=read(HERE/"light_order.csv")
    detail=rows("budget_prs")
    totals=defaultdict(Counter)
    for p in PRS:
        available=[x for x in orders if int(x["pr"])==p]
        ids=sorted(i for a,i in grid if a==p and (a,i) not in public)
        assert sorted(int(x["index"]) for x in available)==ids
        observations={}
        for i in ids:
            y=labels[p,i,"graph"]
            observations[i]=y["alarm"],y["located"],costs[p,i]
        harmful=int(any(labels[p,i,"graph"]["loss"] for i in ids))
        base=[observations[j] for j in ids]
        durations=CHECK["permutation_time"](base,p)
        for t in detail:
            if int(t["pr"])!=p:
                continue
            m=t["policy"]
            k=int(t["limit"]) if t["kind"]=="count" else float(t["limit"])
            if m=="uniform":
                x=CHECK["permutation_count"](base,k) if t["kind"]=="count" else durations[k]
            else:
                sequence=sorted(available,key=lambda v:int(v[m]))
                assert [int(v[m]) for v in sequence]==list(range(1,len(ids)+1))
                tests=[observations[int(v["index"])] for v in sequence]
                x=CHECK["direct"](tests,k,float("inf")) if t["kind"]=="count" else CHECK["direct"](tests,len(ids),k)
            a,loc,n,wall,over,extra=x
            result=dict(alarm=a,located=loc,tests=n,seconds=wall,hit=a*harmful,miss=harmful*(1-a),
                        unsupported=a*(1-harmful),unconfirmed=harmful*a-loc,over=over,over_seconds=extra)
            group="approximate" if p==1846 else "paired"
            key=(group,t["policy"],t["kind"],t["limit"])
            for key2,z in result.items():
                confirm(t[key2],z)
                totals[key][key2]+=float(z)*gate[p]
    assert len(detail)==480 and len(totals)==160
    for t in rows("budgets"):
        k=(t["sample"],t["policy"],t["kind"],t["limit"])
        for key,value in totals.pop(k).items():
            confirm(t[key],value)
    assert not totals
    print("Replayed all 480 individual budgets and 160 aggregates")


def main():
    if not __debug__:
        raise SystemExit("Use Python with assertions enabled")
    grid,public,links=fixed()
    events,costs,alternate=load(grid,public)
    y,admission=transfer(grid,public,links,events,costs,alternate)
    budget(grid,public,costs,y,admission)


if __name__=="__main__":
    main()
