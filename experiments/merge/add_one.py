"""Exact adjacent decisions on the two published-panel rosters."""
from math import comb,factorial,fsum
from statistics import geometric_mean

from .augment import PREFIX,bits
from .augment_sum import integers,mean_pass,sums
from .build import RESULTS
from .design import read
from .graph_report import ROOT,by
from .stats import write_csv

RULES=("screen","repeated","simultaneous")
ORIG="p0_old"


def values(rows,metric,key,side):
    """Coordinates for a speed estimate, lower bound or upper bound."""
    if metric=="G":
        end={"est":"med","min":"upper","max":"lower"}[side]
        return [r[key+"_"+end] for r in rows]
    assert metric=="T"
    a,b={"est":("time","time"),"min":("floor","ceil"),"max":("ceil","floor")}[side]
    return [(r[key+"_"+a],r[key[:2]+"_new_"+b]) for r in rows]


def score(rows,metric,key,side="est"):
    data=values(rows,metric,key,side)
    if metric=="G":
        return 1/geometric_mean(data)
    old,new=zip(*data)
    return fsum(old)/fsum(new)


def decisions(rows,n,metric,key,side="est"):
    data=values(rows,metric,key,side)
    if metric=="G":
        return mean_pass(data[:n],data[n:])
    prices,_=integers([v for p in data for v in p])
    delta=[10*x-11*y for x,y in zip(prices[::2],prices[1::2])]
    return [x>=0 for x in sums(delta[:n],delta[n:])]


def checks(rows,n,metric):
    screened=decisions(rows,n,metric,ORIG)
    good=screened.copy()
    bad=[not v for v in good]
    for key in PREFIX:
        both=decisions(rows,n,metric,key)
        good=[x and y for x,y in zip(good,both,strict=True)]
        bad=[x and not y for x,y in zip(bad,both,strict=True)]
    repeat=(bad,good)
    for key in PREFIX:
        low=decisions(rows,n,metric,key,"min")
        high=decisions(rows,n,metric,key,"max")
        assert all(not a or b for a,b in zip(low,high,strict=True))
        good=[x and y for x,y in zip(good,low,strict=True)]
        bad=[x and not y for x,y in zip(bad,high,strict=True)]
    return screened,repeat,(bad,good)


def positions(mask):
    while mask:
        bit=mask&-mask
        yield bit.bit_length()-1
        mask-=bit


def firsts(n,out):
    """out[s] is a bitset of j outside s for which s -> s+j qualifies."""
    size=1<<n
    assert len(out)==size and all(not (v&m) and 0<=v<size for m,v in enumerate(out))
    if not any(out):
        return [0]*n
    clean=[0]*size
    clean[0]=1
    new=[0]*n
    for mask,count in enumerate(clean):
        if not count:
            continue
        add=out[mask]
        if add:
            new[mask.bit_count()]+=count*add.bit_count()
        free=(size-1)^(mask|add)
        while free:
            bit=free&-free
            clean[mask|bit]+=count
            free-=bit
    first=[v*factorial(n-1-k) for k,v in enumerate(new)]
    assert sum(first)+clean[-1]==factorial(n)
    return first


def edges(n,screen,repeat,bound,marked,strict):
    """Same mask of chosen rows at all five timing references."""
    size=1<<n
    assert len(screen)==size and 0<=strict<size and 0<=marked<size and strict&marked==strict
    out=[[0]*size for _ in RULES]
    tallies=[dict(add_reject=0,add_pass=0,retained=0,retained_fail=0) for _ in range(n)]
    if not any(screen) or all(screen):
        for m in range(size-1):
            if m&marked:
                k=m.bit_count()
                tallies[k]["retained"]+=n-k
                if not screen[0]:
                    tallies[k]["retained_fail"]+=n-k
        return tallies,out
    for m in range(size-1):
        k=m.bit_count()
        t=tallies[k]
        if m&marked:
            t["retained"]+=n-k
            if not screen[m]:
                t["retained_fail"]+=n-k
        free=(size-1)^m
        while free:
            bit=free&-free
            free-=bit
            after=m|bit
            if screen[after]==screen[m]:
                continue
            if screen[m]:
                t["add_reject"]+=1
                continue
            t["add_pass"]+=1
            if not m&marked:
                continue
            out[0][m]|=bit
            if repeat[0][m] and repeat[1][after]:
                out[1][m]|=bit
                if m&strict and bound[0][m] and bound[1][after]:
                    out[2][m]|=bit
    return tallies,out


def witness(base,held,metric,out,strict):
    k,subset,j=min((m.bit_count(),tuple(positions(m)),next(positions(em)))
                   for m,em in enumerate(out) if em)
    pre=base+[held[i] for i in subset]
    post=pre+[held[j]]
    selected=[held[i] for i in subset if held[i]["alarm"] and held[i]["strict" if strict else "loss"]]
    def ids(items):
        return "|".join(str(v["index"]) for v in items)
    w=dict(k=k,before_ids=ids(pre[len(base):]),signal_ids=ids(selected),added=held[j]["index"])
    assert selected and len(post)==1+len(pre) and held[j] not in pre
    for name,r,ext,side in (("before",pre,max,"max"),("after",post,min,"min")):
        w[name]=score(r,metric,ORIG)
        w[name+"_repeat"]=ext(score(r,metric,p) for p in PREFIX)
        w[name+"_limit"]=ext(score(r,metric,p,side) for p in PREFIX)
    return w


def audit(p,items,prior):
    items=sorted(items,key=lambda t:(1-t["public"],t["index"]))
    b=int(p["panel"])
    base,held=items[:b],items[b:]
    n=len(held)
    assert n==16 and len({r["index"] for r in items})==len(items)
    assert all(r["public"] and not r["alarm"] for r in base) and not any(r["public"] for r in held)
    marked,strict=[bits(int(t[k] and t["alarm"]) for t in held) for k in ("loss","strict")]
    summary,curves,examples=[],[],[]
    for metric in ("G","T"):
        screen,repeat,bound=checks(items,b,metric)
        assert int(screen[0])==int(prior["original_pass"] if metric=="T" else 1)
        assert int(all(screen))==int(prior["screen_always"] if metric=="T" else p["always"])
        assert int(screen[-1])==int(prior["all_pass"] if metric=="T" else p["all_pass"])
        tallies,found=edges(n,screen,repeat,bound,marked,strict)
        assert sum(r["add_reject"]+r["add_pass"] for r in tallies)<=n*2**(n-1)
        last=factorial(n)
        for rule,out in zip(RULES,found,strict=True):
            key=dict(sample=p["sample"],pr=int(p["pr"]),frame=p["frame"],metric=metric,rule=rule)
            first=firsts(n,out)
            count=[0]*n
            for m,h in enumerate(out):
                if h:
                    count[m.bit_count()]+=h.bit_count()
            hit=sum(first)
            assert 0<=hit<=last and bool(hit)==any(count)
            last=hit
            for k,r in enumerate(tallies):
                denom=comb(n,k)*(n-k)
                total=factorial(n)
                assert count[k]<=min(r["retained_fail"],r["add_pass"])
                assert first[k]<=count[k]*factorial(k)*factorial(n-k-1)
                curves.append(dict(**key,k=k,edges=denom,**r,events=count[k],adjacent=count[k]/denom,
                                   first_orders=first[k],first_prob=first[k]/total))
            if hit:
                examples.append(dict(**key,**witness(base,held,metric,out,rule=="simultaneous")))
            summary.append(dict(**key,original=int(screen[0]),harm=int(p["harm"]),every=int(p["every"]),
                                panel=b,n=n,orders=total,hit_orders=hit,prob=hit/total,
                                add_reject=sum(r["add_reject"] for r in tallies),
                                add_pass=sum(r["add_pass"] for r in tallies),events=sum(count),
                                earliest=next((k for k,h in enumerate(count) if h),None)))
    return summary,curves,examples


def main(root=RESULTS,dest=ROOT):
    def identity(t):
        return t["sample"],t["pr"],t["index"]
    t_values={identity(z):z for z in read(dest/"augment_sum_inputs.csv")}
    rows=[]
    for t in read(dest/"augment_inputs.csv"):
        other=t_values.pop(identity(t))
        assert all(t[k]==other[k] for k in t.keys()&other.keys())
        rows.append({k:(float(v) if k.startswith(("p0_","p1_","p2_")) or k=="first" else
                        v if k in ("sample","frame") else int(v)) for k,v in (t|other).items()})
    assert len(rows)==443 and not t_values
    groups=by(rows,("sample","pr"))
    census={int(t["pr"]):t for t in read(dest/"augment_sum_panels.csv")}
    results=[[],[],[]]
    for panel in read(dest/"augment_panels.csv"):
        p=int(panel["pr"])
        stats=audit(panel,groups.pop((panel["sample"],p)),census.pop(p))
        for target,data in zip(results,stats,strict=True):
            target.extend(data)
    assert not groups and not census and len(results[0])==102 and len(results[1])==1632
    for kind,table in zip(("panels","steps","examples"),results,strict=True):
        write_csv(dest/f"add_one_{kind}.csv",table)
    print("recomputed",len(results[0]),"panel decisions,",len(results[2]),"examples")


if __name__=="__main__":
    main()
