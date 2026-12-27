"""Fixed length census and independently stratified full-forward estimates."""
from argparse import ArgumentParser
from collections import Counter
from itertools import product
from pathlib import Path
from statistics import mean, median

from .build import RESULTS
from .graph_report import ROOT, by
from .stats import lower_rank, write_csv
from .traffic_check import PARENTS, parse
from .traffic_design import (FILES, KINDS, MEASURES, MODELS, REPLICATES, STRATA, definition,
                             distributions, verify)


def agreed(lo, hi, valid, stable, margin=1.0):
    assert lo<=hi
    if not valid:
        return "invalid"
    if not stable:
        return "unstable"
    if lo>margin:
        return "loss"
    if hi< -margin:
        return "gain"
    if lo>= -margin and hi<=margin:
        return "bounded"
    return "unresolved"


def local_point(g):
    assert len(g)==3 and sorted(q["run"] for q in g)==[0,1,2]
    held = [x for x in g if x["run"]]
    valid = min(v["valid"] for v in g)
    stable = int(all(1/1.05<=x["duplicate"]<=1.05 or abs(x["duplicate_us"])<2 for x in held))
    outcome = dict(valid=valid,stable=stable,usable=int(valid and stable),repair=min(v["repair"] for v in g))
    for tag in ("","joint_"):
        def limits(side,fn):
            return fn(v[f"{base}_new_{tag}{side}"] for v,base in product(held,PARENTS))
        lo,hi,floor = limits("lo",min),limits("hi",max),limits("delta_lo",min)
        assert lo<=hi
        ok = valid and stable
        outcome.update({tag+k:v for k,v in dict(lo=lo,hi=hi,delta_lo=floor,
                       loss=int(ok and lo>20),plus2=int(ok and lo>20 and floor>2),
                       gain=int(ok and hi<100*(1/1.10-1))).items()})
    for col in ("loss","plus2","gain"):
        assert outcome["joint_"+col]<=outcome[col]
    outcome.update({col:mean(v[col] for v in held) for col in
                    ("old_us","old_new_delta","old_new_pct","old_restore_pct")})
    return outcome


def weights(seq, metric):
    return [(n,x[metric]) for n,x in seq.items() if x[metric]>0]


def aggregate(inputs, table, base, arm):
    total = sum(w for _,w in inputs)
    absolute = sum(table[n][base+"_"+arm+"_delta"]*w for n,w in inputs)
    old = sum(table[n][base+"_us"]*w for n,w in inputs)
    relative = sum(table[n][base+"_"+arm+"_pct"]*w for n,w in inputs)
    return dict(old_us=old/total,delta=absolute/total,pct=100*absolute/old,mean_pct=relative/total)


def census(records):
    groups = by(records,("model","n"))
    points = [dict(model=m,n=n,**local_point(g)) for (m,n),g in sorted(groups.items())]
    assert len(points)==len(MODELS)*len(verify())
    counts,estimates = [],[]
    for k in MODELS:
        where = {s["n"]:s for s in points if s["model"]==k}
        raw = {p:{x["n"]:x for x in records if x["run"]==p and x["model"]==k} for p in range(3)}
        assert set(where)==set(verify()) and all(set(z)==set(where) for z in raw.values())
        for source,metric in product(FILES,MEASURES):
            support = weights(distributions()[source],metric)
            label = dict(model=k,trace=source,measure=metric)
            for region in ("all","short","long"):
                part = [(n,w) for n,w in support if region=="all" or (region=="short")== (n<=256)]
                row = dict(**label,region=region,lengths=len(part),mass=sum(w for n,w in part))
                for c in ("valid","stable","usable","loss","plus2","gain","joint_loss","joint_plus2","joint_gain"):
                    row[c] = sum(where[n][c]*w for n,w in part)
                    row[c+"_sizes"] = sum(where[n][c] for n,w in part)
                counts.append(row)
            for r,table in raw.items():
                for base,a in product(PARENTS,("new","restore")):
                    covered = sum(w for n,w in support if table[n]["valid" if a=="new" else "repair"])
                    estimates.append(dict(**label,run=r,arm=a,base=base,valid=covered,total=sum(w for n,w in support),
                                          **aggregate(support,table,base,a)))
    return points,counts,estimates


def panel(g, base, a, local, exact, layers):
    assert len(g)==STRATA and {v["bin"] for v in g}==set(range(STRATA))
    target = "valid" if a=="new" else "repair"
    group = list(enumerate(g))
    result = aggregate([(i,1) for i,v in group],dict(group),base,a)
    duplicate = 100*sum(x["duplicate_us"] for x in g)/sum(x["old_us"] for x in g)
    result.update(duplicate=duplicate,valid=int(all(t[target] for t in g)),
                  above=sum(t[base+"_"+a+"_pct"]>1 for t in g),
                  below=sum(t[base+"_"+a+"_pct"]< -1 for t in g))
    matched = [local[x["n"]] for x in g]
    assert exact["base"]==base and exact["arm"]==a and exact["run"]==0
    predicted = mean(z[base+"_"+a+"_delta"] for z in matched)
    for kind,d,good in (("sample",predicted,min(z[target] for z in matched)),
                        ("hist",exact["delta"],int(exact["total"]==exact["valid"]))):
        estimate = 100*layers*d/result["old_us"]
        gap = estimate-result["pct"]
        result.update({kind+"_valid":min(good,result["valid"]),kind+"_pct":estimate,
                       kind+"_signed":gap,kind+"_absolute":abs(gap)})
    return result


def summarize(z):
    assert len(z)==REPLICATES and {v["rep"] for v in z}==set(range(REPLICATES))
    vals = sorted(x["pct"] for x in z)
    r = lower_rank(len(z),2)
    assert r==3
    d = median(v["duplicate"] for v in z)
    item = dict(valid=min(x["valid"] for x in z),stable=int(abs(d)<1.),drift=d,
                pct=median(vals),lo=vals[r-1],hi=vals[-r],rank=r)
    if "old_us" in z[0]:
        for key in ("mean_pct","delta","old_us"):
            item[key] = median(x[key] for x in z)
        for tag in ("sample","hist"):
            item[tag+"_valid"] = min(v[tag+"_valid"] for v in z)
            for suffix in ("pct","signed","absolute"):
                k = tag+"_"+suffix
                item[k] = median(v[k] for v in z)
        item.update(above=sum(v["above"] for v in z),below=sum(v["below"] for v in z),
                    total=STRATA*len(z))
    return item


def collapse(z):
    assert len(z)==6 and {(v["base"],v["run"]) for v in z}==set(product(PARENTS,range(3)))
    held = [x for x in z if x["run"]]
    primary = [v for v in held if v["base"]=="old"]
    valid, stable = min(x["valid"] for x in z),min(x["stable"] for x in held)
    a,b = min(v["lo"] for v in held),max(v["hi"] for v in held)
    out = dict(valid=valid, stable=stable, pct=mean(v["pct"] for v in primary),lo=a,hi=b,
               classification=agreed(a,b,valid,stable),at2=agreed(a,b,valid,stable,2),
               worst_drift=max(abs(v["drift"]) for v in held))
    for u in primary:
        out["pct"+str(u["run"])] = u["pct"]
    if "old_us" in primary[0]:
        for k in ("mean_pct","delta","old_us"):
            out[k] = mean(v[k] for v in primary)
        for k in ("above","below","total"):
            out[k] = sum(t[k] for t in primary)
        for tag in ("sample","hist"):
            out[tag+"_valid"] = min(t[tag+"_valid"] for t in held)
            for suffix in ("pct","signed","absolute"):
                k = tag+"_"+suffix
                out[k] = mean(v[k] for v in primary)
    return out


def whole(full, records, estimates):
    base = ("model","trace","measure")
    cols = (*base,"arm")
    unit = (*cols,"run","base")
    def pick(rows, attr):
        return {tuple(x[k] for k in attr):x for x in rows}
    local = {k:{q["n"]:q for q in records if not q["run"] and q["model"]==k} for k in MODELS}
    known = pick([z for z in estimates if not z["run"]],(*cols,"base"))
    panels = []
    for key,values in sorted(by(full,(*base,"run","rep")).items()):
        m,trace,measure,r,j = key
        for parent,a in product(PARENTS,("new","restore")):
            prior = known[m,trace,measure,a,parent]
            panels.append(dict(model=m,trace=trace,measure=measure,run=r,rep=j,arm=a,base=parent,
                               **panel(values,parent,a,local[m],prior,definition(m)["layers"])))
    assert len(panels)==len(MODELS)*len(FILES)*len(MEASURES)*3*REPLICATES*4
    diff = []
    for key,g in sorted(by(panels,("model","trace","run","rep","arm","base")).items()):
        z = {x["measure"]:x for x in g}
        assert len(g)==len(z)==3
        for left,right in (("step","flat"),("first","step")):
            p,q = z[left],z[right]
            diff.append(dict(zip(("model","trace","run","rep","arm","base"),key),measure=left+"_minus_"+right,
                             valid=min(p["valid"],q["valid"]),pct=p["pct"]-q["pct"],
                             duplicate=max(abs(p["duplicate"]),abs(q["duplicate"]))))
    runs = [dict(zip(unit,k),**summarize(g)) for k,g in sorted(by(panels+diff,unit).items())]
    # For a difference require drift to pass in both constituent processes.
    index = pick(runs,unit)
    for x in runs:
        if "_minus_" in x["measure"]:
            terms = [index[x["model"],x["trace"],label,x["arm"],x["run"],x["base"]]
                     for label in x["measure"].split("_minus_")]
            x["stable"] = min(v["stable"] for v in terms)
            x["drift"] = max(abs(v["drift"]) for v in terms)
    summary = [dict(zip(cols,k),**collapse(g)) for k,g in sorted(by(runs,cols).items())]
    assert len(summary)==40
    return panels+diff,runs,summary


def main(root=RESULTS,dest=ROOT):
    verify()
    tables,launches = {},[]
    for phase in KINDS:
        checks,timings = [],[]
        for m,r in product(MODELS,range(3)):
            plans,z,t = parse(root/"traffic",m,r,phase)
            launches.extend(plans)
            checks.extend(z)
            timings.extend(t)
        tables[phase] = timings
        write_csv(dest/f"traffic_{phase}_checks.csv",checks)
        write_csv(dest/f"traffic_{phase}_times.csv",timings)
        print(phase,len(checks),"invalid",sum(1-x["valid"] for x in checks))
    assert all(len(g)==8 and len({v["cache"] for v in g})==len({v["first"] for v in g})==1
               for g in by(launches,("model","run")).values())
    points,counts,local = census(tables["local"])
    panels,runs,summary = whole(tables["full"],tables["local"],local)
    for label,v in (("launches",launches),("census",points),("coverage",counts),("weighted",local),
                    ("panels",panels),("runs",runs),("impact",summary)):
        write_csv(dest/f"traffic_{label}.csv",v)
    print("Forward estimates",Counter(x["classification"] for x in summary if x["arm"]=="new"))


if __name__=="__main__":
    cli = ArgumentParser()
    cli.add_argument("--smoke",type=Path)
    args = cli.parse_args()
    if args.smoke:
        verify()
        for k,phase in product(MODELS,KINDS):
            _,c,t = parse(args.smoke,k,0,phase,True)
            print("Smoke",k,phase,len(c),"primary",sum(x["valid"] for x in c),
                  "restored",sum(x["repair"] for x in c))
            assert not t
    else:
        main()
