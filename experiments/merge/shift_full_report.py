"""From isolated Swin sites to a forward at the same and alternative penalty."""
from collections import Counter
from itertools import product
from statistics import mean,median

from .build import RESULTS
from .bias_full_report import classify
from .framework_check import validate_manifest
from .graph_report import by,ROOT
from .shift_check import whole
from .shift_design import MODELS,DEPLOY,FULL,REPS,sites,assignments
from .shift_report import divide
from .stats import lower_rank,write_csv
from .design import read

AMPS=(64,100)
ARMS=("shift","plain","new")
KEYS=("pr","model","arm","base","penalty","run")


def collapse(tt,arm,den):
    x,y=tt[den],tt[arm]
    assert len(x)==len(y)==21
    return dict(old_us=median(x),new_us=median(y),delta=median(b-a for a,b in zip(x,y)),
                ratio=median(divide(y,x)))


def observations(q,image,rec,z,checks,requests):
    flags={}
    for p,t in rec.items():
        for arm in DEPLOY:
            x=t["parent"][arm]
            native=t["reference"][arm]
            local=t["calls"][arm]
            u=image["same"][arm]
            ok=local["passed"] and x["finite"] and x["top"] and x["rel_l2"]<=.005
            if arm in ("old","aa"):
                assert x["exact"]
            checks.append(dict(q,penalty=p,arm=arm,valid=int(ok),calls=int(local["passed"]),
                               distribution=int(local["probability"]),exact=int(x["exact"]),top=int(x["top"]),
                               relative=x["rel_l2"],native_top=int(native["top"]),native_relative=native["rel_l2"],
                               same=int(u["exact"]),same_top=int(u["top"]),same_relative=u["rel_l2"],
                               image=image["image"]))
            flags[p,arm]=int(ok)
    for arm in ("aa",*ARMS):
        for base in (("old",) if arm=="aa" else ("old","aa")):
            for p in AMPS:
                valid=all(flags[p,a] for a in ("old","aa",arm))
                same=all(image["same"][a]["exact"] for a in ("old","aa",arm))
                requests.append(dict(q,arm=arm,base=base,penalty=p,valid=int(valid),same=int(same),
                                     **collapse(z[p],arm,base)))
            if arm=="aa":
                continue
            # The two ratios are from the same random block.
            a,b=[divide(z[p][arm],z[p][base]) for p in (100,64)]
            valid=all(flags[p,c] for p in AMPS for c in ("old","aa",arm))
            requests.append(dict(q,arm=arm,base=base,penalty="interaction",valid=int(valid),
                                 same=int(same),ratio=median(divide(a,b)),old_us=None,new_us=None,delta=None))


def runs(requests):
    k=lower_rank(REPS,1,.025)
    assert k==2
    for key,items in by(requests,KEYS).items():
        assert sorted(t["request"] for t in items)==list(range(REPS))
        x=sorted(t["ratio"] for t in items)
        p=dict(zip(KEYS,key))
        for a in ("old_us","new_us","delta"):
            p[a]=median(t[a] for t in items) if p["penalty"]!="interaction" else None
        yield dict(p,ratio=x[4],lo=x[k-1],hi=x[-k],same=int(all(t["same"] for t in items)),
                   valid=int(all(t["valid"] for t in items)))


def effects(samples):
    for (pr,model),ts in sorted(by(samples,("pr","model")).items()):
        cells={(t["arm"],t["base"],t["penalty"],t["run"]):t for t in ts}
        assert len(cells)==len(ts)==60
        for p,arm in product((*AMPS,"interaction"),ARMS):
            group=[cells[arm,b,p,r] for b in ("old","aa") for r in range(3)]
            held=[t for t in group if t["run"]]
            primary=[t for t in held if t["base"]=="old"]
            lo=min(y["lo"] for y in held)
            hi=max(y["hi"] for y in held)
            valid=int(all(u["valid"] for u in group))
            same=int(all(u["same"] for u in group))
            drift=max(abs(cells["aa","old",j,i]["ratio"]-1)
                      for j in (AMPS if p=="interaction" else (p,)) for i in (1,2))
            label=classify(100*(lo-1),100*(hi-1),drift<.01,1) if valid else "invalid"
            values={k:mean(t[k] for t in primary) if p!="interaction" else None for k in ("old_us","new_us","delta")}
            x=mean(y["ratio"] for y in primary)
            yield dict(pr=pr,model=model,penalty=p,arm=arm,lo=lo,hi=hi,ratio=x,
                       ratio0=cells[arm,"old",p,0]["ratio"],drift=drift,same=same,
                       valid=valid,label=label,**values)


def predict(rows,inventory):
    index={(int(x["pr"]),int(x["site"]),int(x["penalty"]),x["phase"]):x for x in inventory
           if x["dtype"]=="f16"}
    for t in rows:
        pr=t["pr"]
        if t["penalty"] not in AMPS:
            continue
        active=[s for s in sites(t["model"]) if assignments(s,t["arm"])=="new"]
        for method,phase in product(("all","first","role"),("cold","repeat")):
            selected={}
            points=[]
            for s in active:
                k=(s["m"],s["n"])
                if method=="role":
                    k+=int(s["role"]=="shift"),
                if method=="all":
                    k+=s["site"],
                pid=s["site"]
                p=t["penalty"] if s["role"]=="shift" else 0
                points.append(selected.setdefault(k,index[pr,pid,p,phase]))
            # Only pass-zero points enter forecasts.
            ok=all(x["delta0"] for x in points)
            actual=t["delta"]
            estimated=sum(float(x["delta0"]) for x in points) if ok else None
            valid=int(ok and t["label"] not in ("invalid","unstable"))
            scale=100/t["old_us"]
            yield dict(model=t["model"],pr=pr,arm=t["arm"],penalty=t["penalty"],phase=phase,
                       method=method,n=len(active),tested=len(selected),valid=valid,label=t["label"],
                       same=t["same"],measured=actual,estimate=estimated,actual_pp=scale*actual,
                       predicted_pp=scale*estimated if ok else None,error_pp=scale*(estimated-actual) if ok else None)


def summary(scores):
    for key,ts in sorted(by(scores,("pr","arm","penalty","phase","method")).items()):
        assert len(ts)==len(MODELS)
        q=[t for t in ts if t["valid"]]
        hist=Counter(t["label"] for t in ts)
        yield dict(**dict(zip(("pr","arm","penalty","phase","method"),key)),n=len(ts),usable=len(q),
                   tests=sum(t["tested"] for t in ts),calls=sum(t["n"] for t in ts),
                   same=sum(t["same"] for t in q),mae=mean(abs(t["error_pp"]) for t in q) if q else None,
                   null=mean(abs(t["actual_pp"]) for t in q) if q else None,
                   **{m:hist[m] for m in ("gain","loss","bounded","unresolved","unstable","invalid")})


def report(root=RESULTS,dest=ROOT):
    checks=[]
    requests=[]
    builds=validate_manifest(root)
    for m,r in product(MODELS,range(3)):
        for args in whole(m,r,root/"shift_full",builds):
            observations(*args,checks,requests)
    assert len(checks)==4320 and len(requests)==8640
    stages=list(runs(requests))
    rows=list(effects(stages))
    assert len(rows)==len(FULL)*8*9
    scores=list(predict(rows,read(dest/"shift_cases.csv")))
    for name,records in (("checks",checks),("requests",requests),("runs",stages),("effects",rows),
                         ("predictions",scores),("summary",list(summary(scores)))):
        write_csv(dest/f"shift_full_{name}.csv",records)
    return rows


if __name__=="__main__":
    stats=report()
    print(Counter(x["label"] for x in stats if x["penalty"]==100 and x["arm"]=="new"))
