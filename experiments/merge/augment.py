"""Can an optimally chosen augmentation change a benchmark's geometric mean?

Local measurements only. See AUGMENT.md. All masks index the sorted list
of held input IDs. Score comparisons use exact products of binary64 ratios.
"""
from collections import Counter
from itertools import product
from math import comb,isclose,isfinite,prod
from statistics import geometric_mean

from .build import RESULTS
from .design import read
from .graph_report import by,ROOT
from .review_report import FILES,load
from .simultaneous import raw
from .stats import data,lower_rank,median_indices,write_csv

PLANNED=137+90+27*16
RANK=lower_rank(31,PLANNED*2*2*2)
assert RANK==4
indices=sorted(median_indices(31))
assert [indices[i] for i in (249,250,9749,9750)]==[10,10,20,20]
PREFIX=[f"p{r}_{a}" for r,a in product((1,2),("old","aa"))]


def score(ratios):
    """Speed and exact decision without logarithmic comparison near 1.10."""
    assert ratios and all(0<v and isfinite(v) for v in ratios)
    a,b=zip(*(v.as_integer_ratio() for v in ratios))
    return 1/geometric_mean(ratios),int(11**len(a)*prod(a)<=10**len(b)*prod(b))


def split(dest):
    earlier=read(dest/"review_panels.csv")
    paired=read(dest/"review_matched.csv")
    assert len(earlier)==16 and len({(q["pr"],q["index"]) for q in paired})==137
    source={f:load(dest,f)[1] for f in FILES}
    for t in earlier:
        if t["both"]!="1":
            continue
        f=t["frame"]
        p=int(t["pr"])
        matches=[q for q in paired if q["pr"]==t["pr"]]
        assert t["reported_pass"]==t["admitted"]=="1"
        public={int(q["index"]) for q in matches}
        assert len(public)==int(t["inputs"])
        all_reported=all(float(q["published"])>=1.10 for q in matches)
        yield dict(sample="later",frame=f,pr=p,url=t["url"],phase=t["phase"],alt=int(t["alternatives"]),
                   speed0=float(t["speed0"]),losses=int(t["held_harmed"])),source[f][p],public,all_reported
    panels=read(dest/"fw_published_panels.csv")
    shown=read(dest/"fw_published_rows.csv")
    inputs=read(dest/"framework_inputs.csv")
    assert len(panels)==11 and len({(q["pr"],q["index"]) for q in shown})==90
    for t in panels:
        if t["paired"]!="1":
            continue
        matches=[q for q in shown if q["pr"]==t["pr"]]
        public={int(q["index"]) for q in matches}
        assert len(public)==int(t["examples"])
        all_reported=all(float(q["public_speed"])>=1.10 for q in matches)
        assert all_reported==int(t["shown_every"]) and t["shown_pass"]==t["guarded"]=="1"
        menu=[v for v in inputs if t["pr"]==v["pr"] and v["phase"]=="graph"]
        yield dict(sample="framework",frame="FW",pr=int(t["pr"]),url=t["url"],phase="graph",alt=0,
                   speed0=float(t["speed0"]),losses=int(t["hits"])),menu,public,all_reported


def observed(root,keys):
    retained={t for t in keys if t[0]!="FW"}
    for r in range(3):
        selected=raw(root,retained,r)
        for file in sorted((root/"framework").glob(f"*-{r}.jsonl.gz")):
            for t in data(file):
                if t["kind"]!="time" or t["phase"]!="graph":
                    continue
                k="FW",str(t["pr"]),int(t["index"])
                if k in keys:
                    assert k not in selected and t["run"]==r
                    selected[k]=t
        assert set(selected)==keys
        yield selected


def ranks(t,base):
    arms=t["samples"]
    assert len(t["order"])==31 and all(sorted(z)==sorted(arms) for z in t["order"])
    sr=sorted(y/x for x,y in zip(arms[base],arms["new"],strict=True))
    assert len(sr)==31 and sr[0]>0 and isfinite(sr[-1])
    return dict(med=sr[15],lo=sr[10],hi=sr[-11],lower=sr[RANK-1],upper=sr[-RANK])


def arms(root,dest):
    menus=list(split(dest))
    assert Counter(b["sample"] for b,*_ in menus)=={"later":9,"framework":8}
    assert len({b["url"] for b,*_ in menus})==len(menus)
    jobs=[]
    keys=set()
    for b,menu,public,reported in menus:
        held={int(t["index"]) for t in menu if int(t["core"]) and not int(t["dev"])}
        assert len(held)==16 and not public&held
        plan={int(t["index"]):t for t in menu if int(t["index"]) in held|public}
        assert set(plan)==held|public and all(v["valid"]=="1" for v in plan.values())
        jobs.append((b,plan,public,reported))
        keys.update((b["frame"],str(b["pr"]),i) for i in plan)
    timing=list(observed(root,keys))
    for b,plan,public,reported in jobs:
        records=[]
        for i,t in sorted(plan.items()):
            k=b["frame"],str(b["pr"]),i
            row=dict(sample=b["sample"],frame=b["frame"],pr=b["pr"],index=i,public=int(i in public))
            for r in range(3):
                for base in (["old"] if r==0 else ["old","aa"]):
                    v=ranks(timing[r][k],base)
                    if base=="old":
                        assert v["med"]==float(t[f"ratio{r}"])
                    row.update({f"p{r}_{base}_{j}":x for j,x in v.items()})
            loss=int(min(row[f"p{r}_old_lo"] for r in (1,2))>1.2)
            assert loss==int(t["harmed"])
            strict=int(min(row[key+"_lower"] for key in PREFIX)>1.2)
            assert strict<=loss
            row.update(first=row["p0_old_med"],loss=loss,strict=strict,alarm=int(row["p0_old_med"]>1.20))
            records.append(row)
        base=[t for t in records if t["public"]]
        held=[t for t in records if not t["public"]]
        speed,admit=score([t["first"] for t in base])
        assert isclose(speed,b["speed0"]) and admit and not any(t["alarm"] for t in base)
        assert b["losses"]==sum(t["loss"] for t in held)
        b.update(every=int(reported and all(score([t["first"]])[1] for t in base)),panel=len(base),
                 harm=int(bool(b["losses"])),strict=int(any(t["strict"] for t in held)),
                 alarms=sum(t["alarm"] for t in held),joint=sum(t["alarm"]*t["loss"] for t in held))
        yield b,base,held


def curve(base,held,field):
    prefix=[t[field] for t in base]
    ranked=sorted(held,key=lambda t:(-t[field],t["index"]))
    for k in range(len(held)+1):
        ratios=prefix+[t[field] for t in ranked[:k]]
        speed,passed=score(ratios)
        yield dict(k=k,speed=speed,passed=passed,worst=max(ratios),
                   last=ranked[k-1]["index"] if k else None,
                   ids="|".join(str(t["index"]) for t in ranked[:k]))


def bits(seq):
    return sum(int(value)<<i for i,value in enumerate(seq))


EVENTS=("mean","limit","guard","present","detected","hidden","supp_mean","supp_hidden",
        "restored","restored_hidden","removed")


def enumeration(base,held):
    """Exact counts. Compare supplemental-only and combined on identical subsets."""
    n=len(held)
    assert n and all(t["first"]<=1.20 for t in base)
    ratios=[t["first"] for t in held+base]
    unit=max(x.as_integer_ratio()[1] for x in ratios)
    def scale(x):
        a,b=x.as_integer_ratio()
        return 11*a*(unit//b)
    initial=prod(map(scale,ratios[n:]))
    products=[1]
    for x in ratios[:n]:
        factor=scale(x)
        products.extend([v*factor for v in products])
    alarm=bits(t["alarm"] for t in held)
    loss=bits(t["loss"] for t in held)
    power=[(10*unit)**k for k in range(n+len(base)+1)]
    censuses=[Counter() for _ in range(n+1)]
    largest=[0]*(n+1)
    for mask,x in enumerate(products):
        k=mask.bit_count()
        if not k:
            continue
        largest[k]=max(x,largest[k])
        mean=x*initial>power[k+len(base)]
        supplemental=x>power[k]
        limit=bool(mask&alarm)
        detected=bool(mask&alarm&loss)
        counts=censuses[k]
        for key,flag in zip(EVENTS,(mean,limit,mean or limit,bool(mask&loss),detected,detected and not mean,
                                   supplemental,detected and not supplemental,supplemental and not mean,
                                   supplemental and not mean and detected,mean and not supplemental),strict=True):
            counts[key]+=int(flag)
    worst=sorted(map(scale,ratios[:n]),reverse=True)
    for k in range(1,n+1):
        assert largest[k]==prod(worst[:k])
        v=censuses[k]
        assert v["hidden"]-v["supp_hidden"]<=v["restored_hidden"]<=v["restored"]
        assert v["supp_mean"]-v["restored"]+v["removed"]==v["mean"]
        assert v["detected"]==comb(n,k)-comb(n-(alarm&loss).bit_count(),k)
        yield dict(k=k,count=comb(n,k),**v)


def audit(b,base,held):
    ident={k:b[k] for k in ("sample","pr","frame","harm","every")}
    fields=["first",*[name+"_"+a for name in PREFIX for a in ("med","upper")]]
    paths={name:list(curve(base,held,name)) for name in fields}
    trials=list(enumeration(base,held))
    line=paths["first"]
    assert len(trials)==16 and len(line)==17
    worst=min(line[1:],key=lambda t:t["speed"])
    def check(keys):
        return int(all(t["passed"] for f in keys for t in paths[f]))
    lower=min((t["speed"],f,t["k"]) for f in fields if f.endswith("_upper") for t in paths[f])
    repeat=check([f for f in fields if f.endswith("_med")])
    supported=check([f for f in fields if f.endswith("_upper")])
    assert supported<=repeat
    for k,row in enumerate(trials,1):
        assert (row["mean"]==0)==bool(line[k]["passed"])
    # The largest permissible ratio for an added input follows by solving the product inequality.
    limit=(10/11)**(1+len(base))/prod(t["first"] for t in base)
    bad=[t for t in held if t["loss"]]
    if bad:
        just=[t["first"] for t in base+bad]
        at_risk,ok=score(just)
        harmed=max(t["first"] for t in bad)
        blocking=int(any(t["alarm"] for t in bad))
    else:
        at_risk=ok=harmed=blocking=None
    summary=dict(**b,allow=limit,maximum=line[1]["worst"],worst_id=line[1]["last"],one=line[1]["speed"],
                 one_pass=line[1]["passed"],only=at_risk,only_pass=ok,only_limit=blocking,largest_loss=harmed,
                 minimum=worst["speed"],minimum_k=worst["k"],minimum_ids=worst["ids"],
                 first_reject=next((t["k"] for t in line if not t["passed"]),None),all=line[-1]["speed"],
                 all_pass=line[-1]["passed"],always=check(["first"]),repeat=repeat,lower=lower[0],ref=lower[1],
                 lower_k=lower[2],supported=supported,strict_both=supported*b["strict"])
    if bad:
        assert summary["always"]<=ok
    return (summary,[dict(**ident,**t) for t in trials],
            [dict(**ident,field=key,**v) for key,path in paths.items() for v in path])


def summarize(prs,tests):
    for name in ("later","framework"):
        for scope in ("panel","every","same"):
            def relevant(t):
                return t["sample"]==name and (scope!="every" or t["every"]) and (scope!="same" or not t["alt"])
            keep=[t for t in prs if relevant(t)]
            if not keep:
                continue
            pos=[t for t in keep if t["harm"]]
            selected={t["pr"] for t in keep}
            n=len(pos)
            row=dict(sample=name,scope=scope,prs=len(keep),inputs=sum(t["panel"] for t in keep),
                     harm=n,losses=sum(t["losses"] for t in keep),alarms=sum(t["alarms"] for t in keep),
                     confirmed_alarms=sum(t["joint"] for t in keep),alarm_prs=sum(t["joint"]>0 for t in keep),
                     extra_prs=sum(not t["harm"] and t["alarms"]>0 for t in keep),
                     always_ids="|".join(str(t["pr"]) for t in pos if t["always"]),
                     strict_both_ids="|".join(str(t["pr"]) for t in pos if t["strict_both"]))
            row.update({k:sum(t[k] for t in pos) for k in
                        ("strict","one_pass","only_pass","only_limit","all_pass","always","repeat","supported","strict_both")})
            for k in range(1,17):
                z=[t for t in tests if t["sample"]==name and t["pr"] in selected and t["k"]==k]
                assert len(z)==len(keep)
                d=comb(16,k)
                rates={}
                for event in EVENTS:
                    for label,p in (("bad",1),("other",0)):
                        rates[label+"_"+event]=sum(t[event] for t in z if t["harm"]==p)/d
                assert rates["bad_mean"]<=n-row["always"] and rates["bad_detected"]<=row["alarm_prs"]
                yield dict(**row,k=k,denom=d,**rates)


def main(root=RESULTS,dest=ROOT):
    checks=[]
    prs=[]
    tests=[]
    curves=[]
    for meta,base,held in arms(root,dest):
        checks.extend(base+held)
        record,trial,lines=audit(meta,base,held)
        prs.append(record)
        tests.extend(trial)
        curves.extend(lines)
    assert len(checks)==171+17*16 and len(tests)==272 and len(curves)==17*17*9
    summary=list(summarize(prs,tests))
    for name,t in (("inputs",checks),("panels",prs),("tests",tests),("curves",curves),("summary",summary)):
        write_csv(dest/f"augment_{name}.csv",t)
    for v in summary:
        if v["k"]==16 and v["scope"]!="same":
            print(v["sample"],v["scope"],"passes",v["prs"],"harmful",v["harm"],
                  "always",v["always"],"strict",v["strict_both"])


if __name__=="__main__":
    main()
