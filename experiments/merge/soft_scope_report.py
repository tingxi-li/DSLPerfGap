"""Reference-specific outcomes after the guard and reciprocal interventions."""
from collections import Counter
from itertools import product
from statistics import mean,median
from .build import RESULTS
from .framework_check import validate_manifest
from .graph_report import by,ROOT
from .soft_scope_check import job
from .soft_scope_design import (TARGETS,CONTROL,FRIEND,PADDING,PHASES,MODELS,REPS,sites)
from .soft_scope_build import manifest
from .stats import write_csv,lower_rank
from .topk_switch_report import precise,stable

FAMILY=144*2*2*2*7*2
RANK=lower_rank(31,FAMILY)
assert RANK==4
TAGS=("loss","gain","bounded","unresolved","invalid","unstable")
EFFECTS=tuple((base,a) for base,opt in TARGETS.items() for a in opt)


def timing(w,ref,a):
    x,y=w[ref],w[a]
    if len(x)!=31:
        assert len(x)==len(y)==21
        q=sorted(round(v*1e6)/round(u*1e6) for u,v in zip(x,y))
    else:
        # Paired estimates are always intervention / reference.
        q=sorted(map(float,precise(y,x)))
    fields=dict(old_us=median(x),new_us=median(y),ratio=median(q),
                delta=median(b-v for b,v in zip(y,x,strict=True)))
    if len(q)==31:
        fields.update(lo=q[10],hi=q[20],lower=q[RANK-1],upper=q[-RANK])
    return fields


def valid(obs,base,arm,model=False):
    keys=(base,CONTROL[base],arm)
    match=arm not in FRIEND or obs["same"][arm]
    if model:
        quality=all(not obs["calls"][a][k] for a in keys for k in ("failure","distribution"))
        dist=obs["comparisons"][base][arm]
        ok=dist["finite"] and dist["top"] and dist["rel_l2"]<=.005
        return dict(valid=int(match and quality and ok),exact=int(dist["exact"]),link=int(match),
                    local=int(quality),top=int(dist["top"]),relative=dist["rel_l2"],
                    stock=int(obs["stock"][arm]["top"]))
    quality=all(obs["quality"][a]["valid"] and obs["quality"][a]["checks"]["y"]["distribution"] for a in keys)
    return dict(valid=int(quality and match),link=int(match),local=int(quality),
                exact=int(obs["outputs"][base]==obs["outputs"][arm]))


def collect(model,r,folder,libs,patches,local,full):
    stamp,bank,network=job(model,r,folder,libs,patches)
    for base,a in EFFECTS:
        identifies=dict(model=model,base=base,arm=a,run=r)
        aa=CONTROL[base]
        for s in sites(model):
            j=s["site"]
            obs,values=bank[j]
            t=dict(**identifies,site=j,role=s["role"],m=s["m"],n=s["n"],pad=PADDING[s["n"]],
                   image=stamp,**valid(obs,base,a))
            for phase,w in values.items():
                key=dict(**t,phase=phase,stable=stable(w[aa],w[base]))
                for ref in (base,aa):
                    local.append(dict(**key,reference=ref,**timing(w,ref,a)))
        for j,(obs,w) in network.items():
            duplicate=timing(w,base,aa)["ratio"]
            key=dict(**identifies,image=obs["image"],request=j,aa=duplicate,**valid(obs,base,a,True))
            for ref in (base,aa):
                full.append(dict(**key,reference=ref,**timing(w,ref,a)))

def local_label(good,ok,low,high):
    if not good:
        return "invalid"
    if not ok:
        return "unstable"
    if low>1.2:
        return "loss"
    if high<10/11:
        return "gain"
    return "bounded" if low>10/11 and high<1.1 else "unresolved"


def local_cases(rows):
    fields=("model","site","role","m","n","pad","phase","base","arm")
    for ident,members in sorted(by(rows,fields).items()):
        meta=dict(zip(fields,ident))
        b=meta["base"]
        v={(t["run"],t["reference"]):t for t in members}
        assert len(members)==len(v)==6 and len({t["image"] for t in members})==3
        ref=v[0,b]
        held=[t for t in members if t["run"]]
        good=int(all(t["valid"] for t in members))
        ok=int(all(t["stable"] for t in held))
        lo,hi=min(t["lo"] for t in held),max(t["hi"] for t in held)
        x,y=min(t["lower"] for t in held),max(t["upper"] for t in held)
        label=local_label(good,ok,lo,hi)
        strict=local_label(good,ok,x,y)
        assert strict in (label,"unresolved")
        means={k:mean(v[r,b][k] for r in (1,2)) for k in ("ratio","delta","old_us","new_us")}
        yield dict(**meta,valid=good,stable=ok,exact=int(all(t["exact"] for t in members)),
                   link=int(all(t["link"] for t in members)),delta0=ref["delta"],ratio0=ref["ratio"],
                   valid0=ref["valid"],label=label,strict=strict,lo=lo,hi=hi,lower=x,upper=y,**means)

def ratio_label(low,high,ok):
    if not ok:
        return "unstable"
    if low>1.01:
        return "loss"
    if high<.99:
        return "gain"
    return "bounded" if low>.99 and high<1.01 else "unresolved"


def model_cases(requests):
    fields=("model","base","arm")
    for ident,members in sorted(by(requests,fields).items()):
        meta=dict(zip(fields,ident))
        b=meta["base"]
        main=[t for t in members if t["reference"]==b]
        assert len(members)==2*len(main)==REPS*6 and len({t["image"] for t in main})==3*REPS
        runs={}
        for (r,q),draws in by(members,("run","reference")).items():
            assert sorted(t["request"] for t in draws)==list(range(9))
            v=sorted(t["ratio"] for t in draws)
            summary={k:median(t[k] for t in draws) for k in ("aa","old_us","new_us","delta")}
            runs[r,q]=dict(**summary,lo=v[1],hi=v[7],ratio=v[4])
        assert len(runs)==6
        held=[z for (r,ref),z in runs.items() if r!=0]
        low,high=min(v["lo"] for v in held),max(v["hi"] for v in held)
        drift=max(abs(t["aa"]-1) for t in held)
        good=int(all(t["valid"] for t in main))
        ok=all(.99<z["aa"]<1.01 for z in held)
        label=ratio_label(low,high,ok) if good else "invalid"
        means={k:mean(runs[i,b][k] for i in (1,2)) for k in ("ratio","delta","old_us","new_us")}
        checks={key+"_n":sum(t[key] for t in main) for key in ("valid","local","link","exact","top","stock")}
        yield dict(**meta,valid=good,stable=int(ok),label=label,aa=drift,ratio0=runs[0,b]["ratio"],
                   lo=low,hi=high,**means,**checks,maximum=max(t["relative"] for t in main if t["relative"] is not None))


def projections(full,local):
    pools=by(local,("model","base","arm","phase"))
    for row,ph in product(full,PHASES):
        ident={k:row[k] for k in ("model","base","arm","label")}
        points=pools[row["model"],row["base"],row["arm"],ph]
        assert len(points)==len(sites(row["model"]))
        factor=100/row["old_us"]
        target=row["delta"]*factor
        ok=int(all(t["valid0"] for t in points))
        guess=sum(t["delta0"] for t in points)*factor if ok else None
        yield dict(**ident,phase=ph,n=len(points),valid=int(ok and row["valid"] and row["stable"]),
                   actual_pp=target,estimate_pp=guess,error_pp=guess-target if ok else None)


def local_bins(local):
    for key,group in sorted(by(local,("base","arm","phase")).items()):
        b,a,ph=key
        assert len(group)==144
        for n in (0,*PADDING):
            for role in ("all","plain","shift"):
                q=[t for t in group if (t["n"]==n or n==0) and
                   (role=="all" or (role=="shift")== (t["role"]=="shift"))]
                z=[t for t in q if t["valid"] and t["stable"]]
                hist={}
                for k,s in (("label",""),("strict","strict_")):
                    freq=Counter(t[k] for t in q)
                    hist.update({s+f:freq[f] for f in TAGS})
                    assert sum(hist[s+f] for f in TAGS)==len(q)
                yield dict(base=b,arm=a,phase=ph,n=n,role=role,planned=len(q),usable=len(z),
                           exact=sum(t["exact"] for t in q),median=median(t["ratio"] for t in z) if z else None,
                           delta=sum(t["delta"] for t in z),**hist)


def main(root=RESULTS,dest=ROOT):
    site,model=[],[]
    libs=validate_manifest(root)
    patches=manifest(root)
    for m,r in product(MODELS,range(3)):
        collect(m,r,root/"soft_scope",libs,patches,site,model)
    local=list(local_cases(site))
    full=list(model_cases(model))
    assert len(site)==144*7*2*6 and len(model)==8*7*6*9
    assert len(local)==2016 and len(full)==56
    for name,items in dict(runs=site,requests=model,sites=local,models=full,
                           predictions=list(projections(full,local)),counts=list(local_bins(local))).items():
        write_csv(dest/f"soft_scope_{name}.csv",items)
    print("contrasts",Counter(q["label"] for q in full))


if __name__=="__main__":
    main()
