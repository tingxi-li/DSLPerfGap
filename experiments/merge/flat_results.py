"""K2b. Numeric eligibility first. Separate cluster, layout and single-site effects."""
from collections import Counter
import json
from statistics import median

from .flat_check import DRIVER,KEYS,LOCAL
from .flat_design import REPS,arms,layouts
from .graph_report import by
from .stats import bound
from .zoo_report import percentile

MD=(*KEYS,"phase","base","arm")
LD=(*KEYS,"phase","slot")
AXES=(*KEYS[:3],"phase","base","arm")
PAIRS=(("packed","native"),("packed","restored"),("isolated","native"),("restored","native"),
       ("packed","isolated"))


def one(items,fields):
    out={}
    for k in fields:
        values={z[k] for z in items}
        assert len(values)==1,(k,values)
        out[k],=values
    return out


def triple(items):
    x=sorted(items,key=lambda q:q["run"])
    assert [q["run"] for q in x]==[0,1,2]
    return x


def compress(items,keys):
    for tags,values in sorted(by(items,keys).items()):
        r0,r1,r2=triple(values)
        lo=min(r1["lo"],r2["lo"])
        hi=max(r1["hi"],r2["hi"])
        stable=min(r1["stable"],r2["stable"])
        code=dict(zip(keys,tags))
        code.update(lower=lo,upper=hi,
                    delta_lower=min(r1["delta_lo"],r2["delta_lo"]),
                    delta_upper=max(r1["delta_hi"],r2["delta_hi"]),
                    stable=stable,aa=max(abs(z["aa"]-1) for z in (r1,r2)))
        for column in ("ratio","old_us","new_us","delta"):
            code[column]=(r1[column]+r2[column])/2
            for z in (r0,r1,r2):
                code[column+str(z["run"])]=z[column]
        yield code,(r0,r1,r2)


def local_results(definitions,timing):
    desc={}
    for tags,v in by(definitions,(*KEYS,"slot")).items():
        a,b,c=triple(v)
        desc[tags]=dict(**one(v,("name","first","frequency","shape","stride","eps","contiguous",
                                "wmod","bmod","path","size")),
                        seconds0=a["seconds"],valid=int(all(x["valid"] for x in v)),
                        exact=int(all(x["exact"] for x in v)),strict=int(all(x["strict"] for x in v)),
                        abs_max=max(x["abs_max"] for x in v))
    assert len(timing)==len(desc)*len(LOCAL)*3
    family=len(desc)*len(LOCAL)*2
    for v in timing:
        v.update(strict_lo=bound(v.pop("ratios"),family),
                 stable=int(1/1.05<=v["aa"]<=1.05 or abs(v["aa_delta"])<2))
    for z,(a,b,c) in compress(timing,LD):
        q=desc[tuple(z[k] for k in (*KEYS,"slot"))]
        ok=q["valid"]
        lower=min(b["strict_lo"],c["strict_lo"])
        harm=bool(ok and z["lower"]>1.20)
        z.update(q,alarm=int(a["ratio"]>1.20),harm=int(harm),gain=int(ok and z["upper"]<1/1.10),
                 robust=int(harm and z["stable"] and lower>1.20 and z["delta_lower"]>2),
                 strict_lo=lower,family=family)
        yield z


def numeric(checks):
    for tags,values in sorted(by(checks,(*KEYS,"arm")).items()):
        z=dict(zip((*KEYS,"arm"),tags))
        assert {(x["run"],x["request"]) for x in values}=={(r,k) for r in range(3) for k in range(REPS)}
        assert len(values)==3*REPS
        z.update(n=len(values),examples=len(values)*z["batch"])
        for k in ("valid","strict","exact","stock_exact","argmax","stock_argmax","native","native_exact","native_argmax"):
            z[k]=sum(v[k] for v in values)
        for k in ("old_max","stock_max","l2","native_max"):
            z[k]=max(v[k] for v in values)
        z["pass_all"]=int(z["valid"]==len(values))
        yield z


def drivers(timings):
    for key,v in by(timings,(*MD,"run")).items():
        assert sorted(z["request"] for z in v)==list(range(REPS))
        z=dict(zip((*MD,"run"),key))
        z.update(percentile([q["ratio"] for q in v]))
        d=percentile([q["delta"] for q in v])
        z.update(delta=d["ratio"],delta_lo=d["lo"],delta_hi=d["hi"])
        z.update({k:median(q[k] for q in v) for k in ("aa","aa_delta","old_us","new_us")})
        z.update(stable=int(abs(z["aa"]-1)<.01))
        yield z


def direction(valid,stable,lo,hi):
    if not valid:
        return "ineligible"
    if not stable:
        return "unstable"
    if lo>1.01:
        return "slower"
    if hi<.99:
        return "faster"
    return "inside" if lo>=.99 and hi<=1.01 else "unresolved"


def effects(plans,checks,processes):
    saved={tuple(q[k] for k in (*KEYS,"arm")):q for q in checks}
    observed={t:one(v,("sites","slots","affected","used","locations","sequence","packed","addresses"))
              for t,v in by(plans,(*KEYS,"arm")).items()}
    assert observed.keys()==saved.keys()
    for z,(a,b,c) in compress(processes,MD):
        setting=tuple(z[k] for k in KEYS)
        ref,q=(saved[(*setting,z[k])] for k in ("base","arm"))
        valid=min(ref["pass_all"],q["pass_all"])
        z.update(observed[(*setting,z["arm"])])
        z.update(valid=valid,direction=direction(valid,z["stable"],z["lower"],z["upper"]),
                 native_agree=int(min(q["native"],ref["native"])==q["n"]),
                 same_class=int(min(q["argmax"],ref["argmax"])==q["examples"]),
                 strict=int(min(q["strict"],ref["strict"])==q["n"]))
        yield z


def contrast_quartiles(left,right):
    result=[]
    for r in range(3):
        def subset(rows):
            return {z["request"]:z for z in rows if z["run"]==r}
        a,b=subset(left),subset(right)
        assert sorted(a)==sorted(b)==list(range(REPS))
        contrasts=[a[j]["delta"]-b[j]["delta"] for j in a]
        d=percentile(contrasts)
        result.append(dict(run=r,median=d["ratio"],lo=d["lo"],hi=d["hi"]))
    return result


def differences(times,models):
    ref={tuple(q[k] for k in MD):q for q in models}
    changes=[q for q in times if q["base"]=="old" and q["arm"] in ("new","aa")]
    for key,group in sorted(by(changes,AXES).items()):
        common=dict(zip(AXES,key))
        grid=by(group,("layout",))
        for l,h in PAIRS:
            if (l,) not in grid or (h,) not in grid:
                continue
            a,b=(ref[(*key[:3],name,*key[3:])] for name in (l,h))
            v=contrast_quartiles(grid[(l,)],grid[(h,)])
            lo=min(x["lo"] for x in v[1:])
            hi=max(x["hi"] for x in v[1:])
            stable=min(a["stable"],b["stable"])
            valid=min(a["valid"],b["valid"])
            result=("ineligible" if not valid else "unstable" if not stable else
                    "positive" if lo>0 else "negative" if hi<0 else "unresolved")
            z=dict(**common,left=l,right=h,intervention=l+"-"+h,stable=stable,valid=valid,
                   matched_calls=a["sites"],changed=a["affected"]-b["affected"],
                   direction=result,lower=lo,upper=hi,
                   native_agree=min(a["native_agree"],b["native_agree"]),
                   estimate=median(x["median"] for x in v[1:]))
            z.update({col+str(q["run"]):q[col] for q in v for col in ("median","lo","hi")})
            yield z


def forecasts(local,models):
    slots=by(local,(*KEYS,"phase"))
    for z in models:
        if z["base"]!="old" or z["arm"] in ("aa","stock"):
            continue
        config=tuple(z[k] for k in KEYS)
        ordinal=json.loads(z["sequence"])
        changed=[ordinal[i] for i in json.loads(z["locations"])]
        counts=Counter(changed)
        for timer in LOCAL:
            loc={q["slot"]:q for q in slots[(*config,timer)]}
            assert set(loc)==set(ordinal)
            assert all(ordinal.count(k)==q["frequency"] for k,q in loc.items())
            valid=z["valid"] and all(loc[j]["valid"] for j in {ordinal[0],*changed})
            pred=sum(n*loc[j]["delta"] for j,n in counts.items())
            naive=loc[ordinal[0]]["delta"]*len(changed)
            baseline=sum(loc[e]["delta"] for e in counts)
            mass=sum(n*loc[e]["old_us"] for e,n in counts.items())
            yield dict(**{k:z[k] for k in (*MD,"sites","affected","used","slots","old_us","ratio",
                                           "direction","stable","delta")},
                       local=timer,valid=int(valid),first_us=naive,unique_us=baseline,predicted_us=pred,
                       error=abs(z["delta"]-pred),first_error=abs(z["delta"]-naive),
                       unique_error=abs(z["delta"]-baseline),exposure=mass/z["old_us"],
                       harm=sum(loc[e]["harm"] for e in counts),
                       harmful_sites=sum(n*loc[j]["harm"] for j,n in counts.items()))


def placement_subsets(models):
    key=(*KEYS,"phase")
    for tags,v in sorted(by(models,key).items()):
        arms={q["arm"]:q for q in v if q["base"]=="old"}
        if "aligned" not in arms:
            continue
        act=arms["offset"]
        rest=arms["aligned"]
        all_=arms["new"]
        assert act["used"]+rest["used"]==all_["used"]==act["sites"]
        assert act["affected"]==act["used"]==all_["affected"] and rest["affected"]==0
        valid=min(q["valid"] for q in (act,rest,all_))
        stable=min(q["stable"] for q in (act,rest,all_))
        z=dict(zip(key,tags))
        z.update(sites=act["sites"],reverted=act["used"],valid=valid,stable=stable,
                 combined=all_["delta"],offset=act["delta"],aligned=rest["delta"],
                 effect=all_["direction"],only_offset=act["direction"],only_aligned=rest["direction"],
                 residual_us=all_["delta"]-act["delta"]-rest["delta"])
        yield z
