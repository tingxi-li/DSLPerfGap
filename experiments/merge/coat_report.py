"""Recompute activation, layout and full-graph comparisons for the same Softmax change."""
from collections import Counter
from fractions import Fraction
from itertools import product
from statistics import median, mean

from .build import RESULTS
from .coat_checks import load
from .coat_design import (BATCHES, DTYPES, FULL, KERNEL, LAYOUTS, MODELS, REPS, ROUNDS, SCOPES, check,
                          sites, spec)
from .graph_report import ROOT,by
from .stats import lower_rank,write_csv

CONTEXT=("model","batch","dtype")
AXES=(*CONTEXT,"phase","site","layout","contrast")
PARENTS=("old","aa")
ALL_LAYOUTS=(*LAYOUTS,"interaction")
ENDPOINTS=len(MODELS)*len(DTYPES)*len(BATCHES)*len(ALL_LAYOUTS)*len(PARENTS)*2
K=lower_rank(2*REPS,ENDPOINTS)
assert ENDPOINTS==240 and K==2 and lower_rank(REPS,1,.025)==2


def contrasts(model):
    for a in ("new","twin","x4",*(("first","rest") if model else ())):
        for ref in PARENTS:
            yield a,a,ref
    yield "duplicate","aa","old"
    yield "host","twin","new"
    yield "geometry","x4","twin"


def block(x,y,w=None,z=None):
    """Within each block use y/x and, for the interaction, (y/x)/(z/w)."""
    def units(values):
        return [round(t*1e6) for t in values]
    old,new=units(x),units(y)
    ratios=[Fraction(b,a) for a,b in zip(old,new,strict=True)]
    if w is not None:
        ratios=[q*Fraction(s,t) for q,s,t in zip(ratios,units(w),units(z),strict=True)]
    n=len(x)
    assert n in (31,21)
    delta=[b-a for b,a in zip(new,old,strict=True)]
    point=dict(ratio=float(median(ratios)),delta=median(delta)/1e6 if w is None else "",
               old_us=median(old)/1e6 if w is None else "",new_us=median(new)/1e6 if w is None else "")
    if n==31:
        rate=sorted(ratios)
        point.update(lo=float(rate[10]),hi=float(rate[20]))
    return point


def primary_ok(quality,parent):
    return bool(quality["valid"] and parent["finite"] and parent["rel_l2"]<=.005 and parent["top"])


def locals_meta(sub):
    status={}
    for row in sub:
        if row["kind"]!="check":
            continue
        for tag,z in row["quality"].items():
            s=z["checks"]["y"]
            key=row["site"],row["phase"],tag
            rec=status.setdefault(key,dict(valid=True,mass_ok=True,checked=0))
            rec["valid"] &= z["valid"]
            rec["mass_ok"] &= s["distribution"]
            rec["checked"]+=1
    for q in status.values():
        assert q["checked"]==2
    return status


def image_info(tag,sub):
    for row in sub:
        if row["kind"]=="logits":
            for a in FULL:
                u=row["quality"][a]
                native=row["reference"][a]
                old=row["parent"][a]
                yield dict(**tag,layout=row["layout"],arm=a,request=row["request"],
                           valid=int(primary_ok(u,old)),op_ok=int(u["valid"]),mass_ok=int(u["mass_ok"]),
                           op_peak=u["peak"],op_mass=u["mass"],op_relative=u["relative"],n=u["count"],
                           parent_l2=old["rel_l2"],parent_top=int(old["top"]),parent_same=int(old["exact"]),
                           native_l2=native["rel_l2"],native_top=int(native["top"]),native_same=int(native["exact"]),
                           hash=row["outputs"][a])


def calls(tag,sub,valid):
    """Raw records for each independent batch or activation, including cross-layout interactions."""
    for timing in sub:
        if timing["kind"]!="time":
            continue
        u=timing["samples"]
        phase=timing["phase"]
        full=phase=="model"
        i=timing["request"] if full else timing["site"]
        for contrast,a,ref in contrasts(full):
            for layout in ALL_LAYOUTS:
                modes=LAYOUTS if layout=="interaction" else (layout,)
                samples=[u[m+"-"+v] for m in modes for v in (ref,a)]
                checks=[valid[i,phase,m+"-"+v] for m in modes for v in set(("old","aa",ref,a))]
                values=block(*samples)
                if not full and len(modes)==1:
                    cfg=spec(sites(tag["model"])[i],tag["batch"],tag["dtype"],layout)
                    values.update({k:cfg[k] for k in ("m","n","inner","g","bx","by")})
                yield dict(**tag,phase=phase,layout=layout,site=-1 if full else i,request=i if full else -1,
                           contrast=contrast,arm=a,base=ref,valid=int(all(s["valid"] for s in checks)),
                           mass_ok=int(all(s["mass_ok"] for s in checks)),**values)


def reduce_batches(data):
    names=(*AXES,"run","arm","base")
    for keys,records in by(data,names).items():
        if records[0]["phase"]!="model":
            t,=records
            yield t
            continue
        assert sorted(u["request"] for u in records)==list(range(REPS))
        ratios=sorted(v["ratio"] for v in records)
        row=dict(zip(names,keys,strict=True))
        values={name:median(t[name] for t in records) if keys[5]!="interaction" else ""
                for name in ("old_us","new_us","delta")}
        yield dict(**row,request=-1,valid=int(all(t["valid"] for t in records)),
                   mass_ok=int(all(t["mass_ok"] for t in records)),lo=ratios[1],hi=ratios[-2],
                   ratio=ratios[REPS//2],**values)


def label(valid,stable,lo,hi,full=True,margin=.01):
    if not valid:
        return "invalid"
    if not stable:
        return "unstable"
    left,right=(1.-margin,1.+margin) if full else (10/11,1.20)
    if lo>right:
        return "loss"
    if hi<left:
        return "gain"
    if lo>left and hi<(right if full else 1.10):
        return "bounded"
    return "unresolved"


def effects(records,images):
    controls=by([x for x in records if x["contrast"]=="duplicate"],AXES[:-1])
    full=by(images,(*AXES,"base"))
    for args,cases in by(records,AXES).items():
        first=cases[0]
        m=first["phase"]=="model"
        interaction=first["layout"]=="interaction"
        if first["contrast"]=="duplicate":
            continue
        bases=PARENTS if first["contrast"] in KERNEL or first["contrast"] in ("first","rest") else (first["base"],)
        assert Counter((t["run"],t["base"]) for t in cases)==Counter(product(ROUNDS,bases))
        keys=LAYOUTS if interaction else (first["layout"],)
        aa=[u for k in keys for u in controls[args[:-2]+(k,)] if u["run"]]
        assert len(aa)==2*len(keys)
        if m:
            stable=all(1/1.01<=t["ratio"]<=1.01 for t in aa)
        else:
            stable=all(1/1.05<=t["ratio"]<=1.05 or abs(t["delta"])<2 for t in aa)
        valid=all(x["valid"] for x in cases)
        held=[t for t in cases if t["run"]]
        byrun=sorted([x for x in cases if x["base"]==bases[0]],key=lambda x:x["run"])
        lo=min(t["lo"] for t in held)
        hi=max(t["hi"] for t in held)
        row=dict(zip(AXES,args,strict=True))
        row.update(valid=int(valid),stable=int(stable),mass_ok=int(all(x["mass_ok"] for x in cases)),
                   drift=max(abs(t["ratio"]-1) for t in aa),lo=lo,hi=hi,label=label(valid,stable,lo,hi,m),
                   ratio0=byrun[0]["ratio"],ratio1=byrun[1]["ratio"],ratio2=byrun[2]["ratio"])
        for k in ("ratio","delta","old_us","new_us"):
            if k=="ratio" or not interaction:
                row[k]=mean(t[k] for t in byrun[1:])
        if not interaction and not m:
            row.update({k:first[k] for k in ("m","n","inner","g","bx","by")})
        if m:
            for k in (2,5):
                row[f"band{k}"]=label(valid,stable,lo,hi,m,k/100)
            if first["contrast"]=="new":
                paired=[]
                for base in bases:
                    values=sorted(x["ratio"] for x in full[args+(base,)] if x["run"])
                    assert len(values)==18
                    paired.append((values[K-1],values[-K]))
                lower=min(p[0] for p in paired)
                upper=max(p[1] for p in paired)
                assert lower<=lo<=hi<=upper
                row.update(lower=lower,upper=upper,joint=label(valid,stable,lower,upper))
        yield row



def join(eff):
    keys=(*CONTEXT,"layout")
    for value,group in by(eff,keys).items():
        local=by([t for t in group if t["phase"]!="model"],("phase","contrast"))
        full={t["contrast"]:t for t in group if t["phase"]=="model"}
        assert len(full)==7
        info=dict(zip(keys,value,strict=True))
        n=len(sites(info["model"]))
        for tag,v in full.items():
            for col in ("ratio","lo","hi","label","delta","old_us","new_us","band2","band5","joint","lower","upper"):
                if col in v:
                    info[tag+"_"+col]=v[col]
        for phase in SCOPES:
            for k in ("new","geometry"):
                items=sorted(local[phase,k],key=lambda t:t["site"])
                assert len(items)==n
                name=phase+"_"+k+"_"
                counts=Counter(p["label"] for p in items)
                for flag in ("invalid","unstable","bounded","gain","loss","unresolved"):
                    info[name+flag]=counts[flag]
                info[name+"first"]=items[0]["ratio"]
                info[name+"first_label"]=items[0]["label"]
                if value[-1]=="interaction" or counts["invalid"] or counts["unstable"]:
                    continue
                projection=sum(t["delta"] for t in items)
                info[name+"sum_us"]=projection
                if full[k]["label"] not in ("invalid","unstable"):
                    info[name+"prediction"]=1+projection/full[k]["old_us"]
                    info[name+"error_us"]=projection-full[k]["delta"]
        info["sites"]=n
        yield info


def main(root=RESULTS,dest=ROOT):
    sites_total=check()
    batch_rows=[]
    observations=[]
    timings=[]
    costs=[]
    for model,r in product(MODELS,ROUNDS):
        pieces=load(root/"coat",model,r,root)
        for (t,b),sub in pieces.items():
            tag=dict(model=model,batch=b,dtype=t,run=r)
            valid=locals_meta(sub)
            numeric=list(image_info(tag,sub))
            for row in numeric:
                valid[row["request"],"model",row["layout"]+"-"+row["arm"]]=row
            batch_rows.extend(numeric)
            for x in calls(tag,sub,valid):
                (timings if x["phase"]=="model" else observations).append(x)
            costs.append(dict(**tag,peak=sub[-1]["peak"],seconds=sub[-1]["elapsed_s"],
                              local_checks=sum(x["kind"]=="check" for x in sub),
                              full_checks=len(numeric)))
    records=list(reduce_batches(observations+timings))
    stats=list(effects(records,timings))
    isolated=[t for t in stats if t["phase"]!="model"]
    settings=[t for t in stats if t["phase"]=="model"]
    matrix=list(join(stats))
    cells=len(MODELS)*len(BATCHES)*len(DTYPES)
    assert cells==20 and len(costs)==3*cells
    assert len(timings)==cells*REPS*3*3*13 and len(batch_rows)==cells*REPS*3*2*7
    assert len(observations)==sites_total*4*3*2*3*9
    assert len(isolated)==sites_total*4*2*3*5
    assert len(settings)==cells*3*7 and len(matrix)==cells*3
    for name,rows in (("checks",batch_rows),("costs",costs),("requests",timings),("runs",records),
                      ("sites",isolated),("models",settings),("transfer",matrix)):
        print(name,len(rows))
        write_csv(dest/f"coat_{name}.csv",rows)
    for layout in ALL_LAYOUTS:
        for q in ("new","geometry"):
            cards=[t for t in matrix if t["layout"]==layout]
            print(layout,q,Counter(t[q+"_label"] for t in cards))


if __name__=="__main__":
    main()
