"""What happens when the same augmented panels are judged by total time?"""
from collections import Counter
from math import comb,isfinite,prod
from .augment import PLANNED,PREFIX,RANK,bits,observed
from .build import RESULTS
from .design import read
from .graph_report import by,ROOT
from .stats import lower_rank,write_csv

assert RANK==lower_rank(31,PLANNED*5*2*2)==4


def integers(values):
    pairs=[x.as_integer_ratio() for x in values]
    unit=max(b for a,b in pairs)
    assert all(a>0 and unit%b==0 for a,b in pairs)
    return [a*(unit//b) for a,b in pairs],unit


def sums(base,extra):
    values=[sum(base)]
    for x in extra:
        values.extend([v+x for v in values])
    return values


def mean_pass(base,extra):
    v,d=integers(base+extra)
    scores=[11**len(base)*prod(v[:len(base)])]
    for t in v[len(base):]:
        scores.extend([z*11*t for z in scores])
    powers=[(10*d)**k for k in range(len(v)+1)]
    return [z<=powers[len(base)+i.bit_count()] for i,z in enumerate(scores)]


def minimum(old,new,first):
    """Check the threshold by a linear contrast and save a certificate at each minimum."""
    assert len(old)==len(new) and 0<first<len(old)
    m=len(old)
    v,d=integers(old+new)
    x,y=v[:m],v[m:]
    a,b=sums(x[:first],x[first:]),sums(y[:first],y[first:])
    best=[0]+[None]*(m-first)
    for j,(n,t) in enumerate(zip(a,b)):
        k=j.bit_count()
        i=best[k]
        if i is None or n*b[i]<t*a[i]:
            best[k]=j
    margin=[10*u-11*v for u,v in zip(x,y)]
    signed=sum(margin[:first])
    worst=sorted(margin[first:])
    for k,i in enumerate(best):
        z=[u*b[i]-v*a[i] for u,v in zip(x,y)]
        assert sum(z[:first])+sum(sorted(z[first:])[:k])==0
        assert (signed+sum(worst[:k])>=0)==(10*a[i]>=11*b[i])
    return best,a,b,d


def table(root,dest):
    cases=read(dest/"augment_inputs.csv")
    def key(t):
        return t["frame"],t["pr"],int(t["index"])
    raw=list(observed(root,{key(q) for q in cases}))
    for q in cases:
        row={k:q[k] for k in ("sample","pr","frame","public","index","loss","alarm")}
        row["first"]=float(q["first"])
        for r,run in enumerate(raw):
            sample=run[key(q)]["samples"]
            for a in ("old","new","aa"):
                vals=sorted(sample[a])
                assert len(vals)==31 and all(x>0 and isfinite(x) for x in vals)
                name=f"p{r}_{a}_"
                row.update({name+"time":vals[15],name+"floor":vals[RANK-1],name+"ceil":vals[-RANK]})
        yield row


def prices(rows,name):
    p,a,s=name.split("_")
    left="time" if s=="med" else "floor"
    right="time" if s=="med" else "ceil"
    return [r[f"{p}_{a}_{left}"] for r in rows],[r[f"{p}_new_{right}"] for r in rows]


def passes(first,held,old,new):
    alert=bits(int(t["alarm"]) for t in held)
    confirmed=bits(int(t["loss"]) for t in held)&alert
    geo=mean_pass([t["first"] for t in first],[t["first"] for t in held])
    census=[Counter() for _ in range(len(held)+1)]
    for mask,(x,y,g) in enumerate(zip(old,new,geo,strict=True)):
        h=10*x>=11*y
        z=bool(mask&confirmed)
        veto=bool(mask&alert)
        c=census[mask.bit_count()]
        c["mean_reject"]+=int(not g)
        c["sum_reject"]+=int(not h)
        c["sum_guard"]+=int(not h or veto)
        c["mean_guard"]+=int(not g or veto)
        c["sum_only"]+=int(not h and g)
        c["mean_only"]+=int(not g and h)
        c["alarm"]+=int(z)
        c["sum_miss"]+=int(z and h)
        c["mean_miss"]+=int(z and g)
        c["both_miss"]+=int(z and g and h)
    for k,z in enumerate(census):
        assert z["mean_reject"]-z["sum_reject"]==z["mean_only"]-z["sum_only"]
        assert z["both_miss"]<=min(z["sum_miss"],z["mean_miss"])
        yield dict(k=k,n=comb(len(held),k),**z)


def audit(panel,items,geo):
    keys={k:int(panel[k]) if k in ("pr","strict","every","harm") else panel[k]
          for k in ("sample","pr","strict","every","harm")}
    base=[t for t in items if int(t["public"])]
    held=[t for t in items if not int(t["public"])]
    assert len(held)==16 and len(base)==int(panel["panel"])
    names=["p0_old_med",*[v+"_"+k for v in PREFIX for k in ("med","bound")]]
    series=[]
    keep={}
    trials=[]
    for name in names:
        old,new=prices(base+held,name)
        best,a,b,d=minimum(old,new,len(base))
        for k,mask in enumerate(best):
            assert mask.bit_count()==k
            ids="|".join(t["index"] for j,t in enumerate(held) if (mask>>j)&1)
            series.append(dict(**keys,field=name,k=k,speed=a[mask]/b[mask],
                               passed=int(10*a[mask]>=11*b[mask]),old=a[mask]/d,new=b[mask]/d,ids=ids))
        if name!="p0_old_med":
            continue
        geo_worst=1<<next(i for i,t in enumerate(held) if t["index"]==panel["worst_id"])
        special={"original":0,"one":best[1],"geo_one":geo_worst,"all":len(a)-1}
        if keys["harm"]:
            special["only"]=bits(int(t["loss"]) for t in held)
        for code,i in special.items():
            keep[code]=a[i]/b[i]
            keep[code+"_pass"]=int(10*a[i]>=11*b[i])
        trials=[dict(**keys,**v) for v in passes(base,held,a,b)]
        for t,u in zip(trials[1:],geo,strict=True):
            assert t["k"]==int(u["k"]) and t["n"]==int(u["count"])
            assert t["mean_miss"]==int(u["hidden"]) and t["mean_guard"]==int(u["guard"])
            assert t["mean_reject"]==int(u["mean"])
    result=dict(**keys,**keep,geo_always=int(panel["always"]),geo_supported=int(panel["supported"]))
    for suffix,label in (("p0_old_med","screen"),("med","repeat"),("bound","strict")):
        q=[x for x in series if (x["field"]==suffix if label=="screen" else
                              x["field"].endswith(suffix) and x["field"]!="p0_old_med")]
        minrow=min(q,key=lambda x:x["speed"])
        result.update({label+"_min":minrow["speed"],label+"_k":minrow["k"],
                       label+"_ids":minrow["ids"],label+"_ref":minrow["field"],
                       label+"_always":int(all(t["passed"] for t in q))})
    assert result["strict_always"]<=result["repeat_always"]
    result.update(strict_both=keys["strict"]*result["strict_always"]*result["geo_supported"],
                  both=result["screen_always"]*result["geo_always"])
    return result,trials,series


def summary(prs,tests):
    for sample in ("later","framework"):
        for subset in ("all","original","every"):
            keep=[x for x in prs if x["sample"]==sample and
                  (subset=="all" or (x["original_pass"] if subset=="original" else x["every"]))]
            ids={t["pr"] for t in keep}
            if not ids:
                continue
            positive=[t for t in keep if t["harm"]]
            base=dict(sample=sample,subset=subset,prs=len(ids),harm=len(positive),
                      **{k:sum(t[k] for t in positive) for k in
                         ("original_pass","one_pass","geo_one_pass","all_pass","only_pass","geo_always",
                          "screen_always","both","strict_always","strict_both")})
            for k in range(17):
                z=[x for x in tests if x["sample"]==sample and x["pr"] in ids and x["k"]==k]
                assert len(z)==len(ids)
                out={}
                for bad,tag in ((0,"other"),(1,"bad")):
                    for code in ("mean_reject","sum_reject","mean_only","sum_only","sum_guard","mean_guard",
                                 "alarm","mean_miss","sum_miss","both_miss"):
                        out[tag+"_"+code]=sum(t[code] for t in z if t["harm"]==bad)/comb(16,k)
                yield dict(**base,k=k,**out)


def main(root=RESULTS,dest=ROOT):
    prs=read(dest/"augment_panels.csv")
    records=list(table(root,dest))
    cases=by(records,("sample","pr"))
    geo=by(read(dest/"augment_tests.csv"),("sample","pr"))
    panels=[]
    trials=[]
    bounds=[]
    for t in prs:
        key=t["sample"],t["pr"]
        panel,work,witness=audit(t,cases.pop(key),geo.pop(key))
        panels.append(panel)
        trials.extend(work)
        bounds.extend(witness)
    assert not cases and not geo and len(panels)==17 and len(trials)==17**2
    for name,values in dict(inputs=records,curves=bounds,tests=trials,panels=panels,summary=list(summary(panels,trials))).items():
        write_csv(dest/f"augment_sum_{name}.csv",values)
    print("total-time sensitivity",len(panels),len(bounds))


if __name__=="__main__":
    main()
