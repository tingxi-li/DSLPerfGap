"""Finite-sample distances to the speed and slowdown thresholds."""
import argparse
from collections import defaultdict
from pathlib import Path
from statistics import median

from .analyze import DEFAULT
from .build import RESULTS
from .design import read
from .stability import rank_cut
from .stats import data,write_csv

SCALE=10**6
STEP=1024000
SHIFTS=(0,32000,256000,512000,1024000,2048000)
LOWER=rank_cut()
assert LOWER==10


def units(v):
    n=round(v*SCALE)
    assert n>0 and abs(n/SCALE-v)<1e-10
    return n


def near(n,step=STEP):
    return abs(n-round(n/step)*step)<=5+1.5e-7*n


def margins(blocks):
    """Signed numerators. The divisors for dev and loss are 21 and 11."""
    a,b,c=blocks
    assert len(a)==len(b)==len(c)==31
    gain=sorted(10*t-11*y for t,y in a)[15]
    alarm=sorted(5*y-6*t for t,y in a)[15]
    lo=min(sorted(5*y-6*t for t,y in z)[LOWER] for z in (b,c))
    return gain,alarm,lo


def exact(row,blocks):
    grid=[[tuple(round(t/STEP) for t in pair) for pair in ts] for ts in blocks]
    gain,alarm,loss=margins(blocks)
    vals=[d for t in blocks for p in t for d in p]
    near_step=sum(near(n) for n in vals)
    out=dict(n=len(vals),half=sum(near(n,STEP//2) for n in vals),
             aligned=near_step,double=sum(near(n,2*STEP) for n in vals),
             all_aligned=int(near_step==len(vals)),shortest=min(vals)/SCALE,
             gain_num=gain,alarm_num=alarm,loss_num=loss,gain_margin=gain/(21*SCALE),
             alarm_margin=alarm/(11*SCALE),loss_margin=loss/(11*SCALE))
    after=margins(grid) if out["all_aligned"] else (None,None,None)
    for k,val,snapped,raw in zip(("gain","alarm","loss"),(gain,alarm,loss),after,
                                 ("admitted","alarm","harmed"),strict=True):
        criterion=(lambda v:v>=0) if k=="gain" else (lambda v:v>0)
        flag=int(criterion(val))
        original=int(row[raw])
        out[k]=original
        out[k+"_exact"]=flag
        out[k+"_decimal_diff"]=int(flag!=original)
        out[k+"_step"]=None if snapped is None else int(criterion(snapped))
        out[k+"_step_tie"]=None if snapped is None else int(snapped==0)
        out[k+"_step_diff"]=None if snapped is None else int(original!=criterion(snapped))
    return out


def study(dest=DEFAULT,root=RESULTS):
    lookup={(x["study"],int(x["id"]),int(x["index"])):x for x in read(dest/"pairs.csv")}
    for p in read(dest/"prs.csv"):
        if p["complete"]!="1":
            continue
        i,arm=int(p["id"]),p["study"]
        cells=defaultdict(list)
        for j in (0,1,2):
            for x in data(root/arm/f"{i}-{j}.jsonl.gz"):
                if x["kind"]!="time":
                    continue
                assert x["valid"] and x["run"]==j
                samples=x["samples"]
                pairs=[(units(a),units(b)) for a,b in zip(samples["old"],samples["new"],strict=True)]
                cells[x["index"]].append(pairs)
        assert len(cells)==int(p["n"])
        for idx,blocks in sorted(cells.items()):
            case=lookup[arm,i,idx]
            yield dict(study=arm,series=p["series"],pr=int(p["pr"]),id=i,index=idx,name=case["name"],
                       dev=int(case["dev"]),primary=int(p["primary"]),**exact(case,blocks))


def changes(items):
    by=defaultdict(list)
    for x in items:
        by[x["study"],x["id"]].append(x)
    for group in by.values():
        dev,=[x for x in group if x["dev"]]
        held=[x for x in group if not x["dev"]]
        assert held
        assert all(x["primary"]==dev["gain"] for x in group)
        k=max(held,key=lambda x:x["loss_num"])
        aligned=all(x["all_aligned"] for x in group)
        yield {**{key:dev[key] for key in ("study","series","id","pr","primary")},
               "grid":int(aligned),"n":len(group),"old_loss":int(any(x["loss"] for x in held)),
               "step_admit":dev["gain_step"],"step_loss":int(any(x["loss_step"] for x in held)) if aligned else None,
               "dev":dev["name"],"witness":k["name"],"gain_num":dev["gain_num"],
               "loss_num":k["loss_num"],"gain_margin":dev["gain_margin"],"loss_margin":k["loss_margin"],
               "joint_margin":min(dev["gain_margin"],k["loss_margin"])}


def bounds(change,shift):
    dev=change["gain_num"]
    harm=change["loss_num"]
    g=dev>=21*shift
    h=harm>11*shift
    u=dev>=-21*shift
    v=harm> -11*shift
    primary=bool(change["primary"] and change["old_loss"])
    return dict(dev=int(g),dev_possible=int(u),both=int(g and h),
                fixed_dev=int(change["primary"] and h),possible=int(u and v),affected=int(primary),
                stays=int(primary and g and h),stays_dev=int(primary and g),stays_loss=int(primary and h))


def summarize(items,prs):
    arms=sorted({x["study"] for x in items})
    if "cohort" in arms:
        arms.insert(1,"new")
    for arm in arms:
        def keep(r):
            return (r["series"]=="new" and r["study"]=="cohort") if arm=="new" else r["study"]==arm
        rows=[x for x in items if keep(x)]
        group=[p for p in prs if keep(p)]
        d=[x for x in rows if x["dev"]]
        h=[x for x in rows if not x["dev"]]
        assert len(group)==len(d)>0
        out=dict(study=arm,complete=len(d),inputs=len(rows),primary=sum(p["primary"] for p in group),
                 original=sum(x["primary"]*x["loss"] for x in h),shortest=min(x["shortest"] for x in rows))
        for name in ("n","aligned","half","double","all_aligned"):
            out[name]=sum(x[name] for x in rows)
        for k,subset in (("gain",d),("alarm",h),("loss",h)):
            for t in ("decimal_diff","step_diff","step_tie"):
                key=k+"_"+t
                out[key]=sum(x[key] or 0 for x in subset)
        snapped=[p for p in group if p["grid"]]
        out.update(snappable=len(snapped),snap_admit=sum(p["step_admit"] for p in snapped),
                   snap_both=sum(p["step_admit"] and p["step_loss"] for p in snapped),
                   snap_flips=sum(int((p["primary"] and p["old_loss"])!=(p["step_admit"] and p["step_loss"])) for p in snapped))
        for e in SHIFTS:
            v=[bounds(m,e) for m in group]
            yield dict(**out,shift=e/SCALE,retained_rows=sum(x["primary"] and x["loss_num"]>11*e for x in h),
                       **{k:sum(q[k] for q in v) for k in v[0]})


def analyze(dest=DEFAULT,root=RESULTS):
    items=list(study(dest,root))
    prs=list(changes(items))
    sensitivities=list(summarize(items,prs))
    for name,table in (("precision_cells",items),("precision_prs",prs),("precision",sensitivities)):
        write_csv(dest/(name+".csv"),table)
    print(len(items),"inputs",len(prs),"complete PRs")


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--replica",action="store_true")
    opts=cli.parse_args()
    analyze(DEFAULT/"replication" if opts.replica else DEFAULT)
