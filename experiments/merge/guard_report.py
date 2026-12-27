"""K4b. Matched scopes, identical input interventions and request-level contrasts."""
from argparse import ArgumentParser
from collections import Counter
import json
from pathlib import Path

from .build import RESULTS
from .graph_report import ROOT,by
from .guard_check import (ARMS,COUNTS,DEPLOY,FULL,MODELS,PAIRS,REPS,grid,parse,percentile,
                          sites,use)
from .stats import write_csv
from .zoo_contrasts import sign_test

FIELDS=("model","index","slot","phase","before","after")
SCOPE=("new","first","focus","control","omit","reset","pin","l_new")
COMPARE=("aa","new","reset","pin","focus","omit","l_new")


def preflight(folder,models,root=RESULTS):
    for k in models:
        checks,nodes,slots,records,samples=[],[],[],[],[]
        assert not list(parse(root,folder,k,0,checks,nodes,slots,records,samples,smoke=True))
        assert len(records)==len(grid(k)) and len(nodes)==len(records)*len(FULL)+len(slots)*len(ARMS)
        assert len(checks)==len(records)*len(FULL)+len(slots)*len(ARMS)*3
        bad=Counter((r["arm"],r["output"]) for r in checks if not r["valid"])
        print(k,len(records),"settings",len(slots),"slots",sum(r["visits"] for r in slots),
              "sites",len(checks),"checks",round(max(r["peak"] for r in records)/2**30,3),"GiB",bad)


def direction(z,pct=1,rel=False):
    if not z["relative" if rel else "valid"]:
        return "invalid"
    if not z["stable"]:
        return "unstable"
    if z["lower"]>1+pct/100:
        return "slower"
    if z["upper"]<1-pct/100:
        return "faster"
    if z["lower"]>=1-pct/100 and z["upper"]<=1+pct/100:
        return "inside"
    return "unresolved"


def outcome(m):
    a,b,c=sorted(m,key=lambda q:q["run"])
    assert [t["run"] for t in (a,b,c)]==[0,1,2]
    out={k:a[k] for k in (*FIELDS,"height","width","batch","stress")}
    assert all(all(v[k]==x for k,x in out.items()) for v in m)
    out.update(valid=min(v["valid"] for v in m),relative=min(v["relative"] for v in m),
               stable=min(b["stable"],c["stable"]),aa=max(abs(t["aa"]-1) for t in (b,c)),
               lower=min(b["lo"],c["lo"]),upper=max(b["hi"],c["hi"]),
               delta_lower=min(b["delta_lo"],c["delta_lo"]),delta_upper=max(b["delta_hi"],c["delta_hi"]))
    for k in ("ratio","delta","old_us","new_us"):
        out[k]=(b[k]+c[k])/2
        for v in m:
            out[k+str(v["run"])]=v[k]
    if out["phase"]=="full":
        out.update(direction=direction(out),rel_direction=direction(out,rel=True),
                   margin2=direction(out,2),margin5=direction(out,5))
    else:
        out.update(harmed=int(out["valid"] and out["lower"]>1.20),
                   gain=int(out["valid"] and out["upper"]<1/1.1),
                   safe=int(out["valid"] and out["upper"]<=1.20))
    return out


def summaries(cells,slots):
    idx={tuple(r[k] for k in FIELDS):r for r in cells}
    assert len(cells)==len(idx)
    for (k,i),groups in sorted(by(slots,("model","index")).items()):
        q=grid(k)[i]
        defs=sites(q)
        rep=[g for g in groups if g["run"]==0]
        assert len(rep)*3==len(groups) and sum(m["visits"] for m in rep)==COUNTS[k]
        assert len({(t["slot"],t["members"],t["stride"]) for t in groups})==len(rep)
        for arm in SCOPE:
            base,local=("l_old","l_new") if arm=="l_new" else ("old",arm if arm in ("reset","pin") else "new")
            full=idx[k,i,-1,"full",base,arm]
            used=[use(s,arm)!=use(s,base) for s in defs]
            z=dict(**q,arm=arm,total=len(used),used=sum(used),warp=sum(x["warp"] for x in defs),
                   touched=sum(y*x["warp"] for x,y in zip(defs,used)),**{a:full[a] for a in
                        ("valid","relative","stable","direction","rel_direction","old_us","new_us","ratio",
                         "delta","lower","upper","margin2","margin5")})
            for ph in ("evict","repeat"):
                s=[]
                for g in rep:
                    u=json.loads(g["members"])
                    n=sum(used[j] for j in u)
                    s.extend([idx[k,i,g["slot"],ph,base,local]]*n)
                assert len(s)==sum(used)
                ok=all(v["valid"] for v in s)
                delta=sum(v["delta"] for v in s)
                z.update({ph+"_"+name:value for name,value in
                    dict(valid=int(ok),stable=int(all(v["stable"] for v in s)),
                         harmed=sum(v["harmed"] for v in s),gain=sum(v["gain"] for v in s),
                         delta=delta,ratio=1+delta/full["old_us"],error=full["delta"]-delta,
                         base=sum(v["old_us"] for v in s)/full["old_us"]).items()})
            yield z


def contrasts(samples):
    idx={(v["model"],v["batch"],v["run"],v["request"],v["width"],v["after"]):v for v in samples
         if v["stress"] and v["before"] in ("old","l_old") and v["after"] in COMPARE}
    for k in ("resnet","bit"):
        for batch in (1,8):
            for a in COMPARE:
                for l in (191,192):
                    for r in range(3):
                        for j in range(REPS):
                            t,u=[idx[k,batch,r,j,i,a] for i in (l,l+1)]
                            yield dict(model=k,batch=batch,arm=a,left=l,right=l+1,run=r,request=j,
                                       valid=int(t["valid"] and u["valid"]),aa=max(abs(t["aa"]-1),abs(u["aa"]-1)),
                                       prior=t["delta"],later=u["delta"],change=u["delta"]-t["delta"],
                                       shifted=100*(u["ratio"]-t["ratio"]))


def reduce_contrasts(pairs):
    grouped=by(pairs,("model","batch","arm","left"))
    for key,values in sorted(grouped.items()):
        m=by(values,("run",))
        assert set(m)=={(i,) for i in range(3)} and all(len(g)==REPS for g in m.values())
        z=dict(zip(("model","batch","arm","left"),key))
        for v in ("prior","later","change","shifted"):
            ts=[percentile([t[v] for t in m[r,]]) for r in (1,2)]
            z[v]=sum(x["ratio"] for x in ts)/2
            z[v+"_lo"]=min(x["lo"] for x in ts)
            z[v+"_hi"]=max(x["hi"] for x in ts)
        diffs=[v["change"] for v in values if v["run"]]
        drift=max(percentile([t["aa"] for t in m[r,]])["ratio"] for r in (1,2))
        p=sign_test(diffs)
        ok=all(t["valid"] for t in values)
        z.update(right=z["left"]+1,valid=int(ok),stable=int(drift<.01),aa=drift,
                 positive=sum(d>0 for d in diffs),negative=sum(d<0 for d in diffs),n=len(diffs),
                 sign=p,adjusted=min(1,p*len(grouped)),family=len(grouped),
                 direction="invalid" if not ok else "unstable" if drift>=.01 else
                        "positive" if z["change_lo"]>0 else "negative" if z["change_hi"]<0 else "unresolved")
        yield z


def main(root=RESULTS,dest=ROOT):
    checks,nodes,slots,records,samples,runs=[],[],[],[],[],[]
    for k in MODELS:
        for r in range(3):
            runs.extend(parse(root,root/"guard",k,r,checks,nodes,slots,records,samples))
    assert len(records)==60 and sum(v["visits"] for v in slots)==3072
    assert len(samples)==len(records)*len(DEPLOY)*REPS
    assert len(nodes)==len(records)*len(FULL)+len(slots)*len(ARMS)
    assert len(checks)==len(records)*len(FULL)*REPS+len(slots)*len(ARMS)*3
    assert len(runs)==len(records)*len(DEPLOY)+len(slots)*len(PAIRS)*2
    cells=[outcome(v) for v in by(runs,FIELDS).values()]
    scopes=list(summaries(cells,slots))
    pairs=list(contrasts(samples))
    edges=list(reduce_contrasts(pairs))
    assert len(edges)==56 and len(scopes)==160
    for tag,t in dict(records=records,nodes=nodes,checks=checks,slots=slots,requests=samples,runs=runs,
                      cells=cells,scopes=scopes,pairs=pairs,edges=edges).items():
        write_csv(dest/f"guard_{tag}.csv",t)
    for arm in SCOPE:
        print(arm,Counter(v["direction"] for v in scopes if v["arm"]==arm))


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("--smoke",type=Path)
    p.add_argument("--only",nargs="+",choices=MODELS)
    args=p.parse_args()
    if args.smoke:
        preflight(args.smoke,args.only or MODELS)
    else:
        main()
