"""D3. Conditional effects of grouping useful work and dropping idle programs."""
from argparse import ArgumentParser
from collections import Counter
from itertools import product
from pathlib import Path
from statistics import median

from .build import RESULTS
from .design import read
from .graph_report import ROOT,by
from .review_fix_report import classify
from .split_grid_check import history,parse
from .split_grid_design import ARMS,BLOCKS,DUPS,INDEX,plan
from .stats import interval,pair,write_csv

# First arm is always the denominator. Effects are second minus first.
CONTRASTS={
    "base_repeat":("base","aa"),"fixed_repeat":("fixed","bb"),
    "new":("base","fixed"),"repair":("fixed","flat"),"restored":("base","flat"),
    "shortened":("base","flat_live"),"compact":("fixed","flat_live"),
    "flat_trim":("flat","flat_live"),"loop_trim":("loop_cap","loop_live"),
    "loop_cost_cap":("flat","loop_cap"),"loop_cost_live":("flat_live","loop_live"),
    "runtime_cost_live":("flat_live","rt_live"),
    "static32":("loop32","loop64"),"static64":("loop64","loop128"),
    "static_total":("loop32","loop128"),
    "runtime32":("rt32","rt64"),"runtime64":("rt64","rt128"),
    "runtime_total":("rt32","rt128"),"runtime_live":("rt32","rt_live"),
    "dynamic32":("loop32","rt32"),"dynamic64":("loop64","rt64"),
    "dynamic128":("loop128","rt128")}

# Adjacent increments and the change between those increments.
STEPS={"before":(-1,1,0),"after":(0,-1,1),"excess":(1,-2,1)}


def variants(contrast):
    labels=CONTRASTS[contrast]
    return list(product(*[(a,DUPS[a]) if a in DUPS and not contrast.endswith("_repeat") else (a,)
                           for a in labels]))


def steady(t):
    return not (max(t["ratio"],1/t["ratio"])>1.05 and abs(t["delta"])>.5)


def features(g,slot,sm):
    c=g.members[slot]
    t=plan(c,sm,"fixed")
    return dict(case=g.key,center=g.case.length,batch=c.batch,trio=int(g.trio),slot=slot,sm=sm,
                mode=c.mode,mla=int(c.mla),length=c.length,live=t["live"],requested=t["requested"],
                cap=t["cap"],width=t["width"],longest=t["longest"],reused=t["reused"])


def effects(r,g,data,valid,sm):
    for slot,c in enumerate(g.members):
        fields=features(g,slot,sm)
        for key in CONTRASTS:
            for alt,(a,b) in enumerate(variants(key)):
                yield dict(**fields,run=r,valid=valid,contrast=key,alternative=alt,old=a,new=b,
                           **pair(data[slot,a],data[slot,b]))


def inc(data,k,step):
    return [sum(row[i]*c for i,c in enumerate(STEPS[step]))
            for row in zip(*(data[i,k] for i in range(3)),strict=True)]


def edges(r,g,data,valid,sm):
    if not g.trio:
        return
    fields=features(g,1,sm)
    for step in STEPS:
        levels={k:inc(data,k,step) for k in ARMS}
        for a in ARMS:
            x,y,z=interval(levels[a])
            yield dict(**fields,run=r,valid=valid,metric="time",contrast=a,alternative=0,step=step,
                       old="",new=a,delta=x,delta_lo=y,delta_hi=z)
        for key in CONTRASTS:
            for alt,(a,b) in enumerate(variants(key)):
                x,y,z=interval([j-i for i,j in zip(levels[a],levels[b],strict=True)])
                yield dict(**fields,run=r,valid=valid,metric="change",contrast=key,alternative=alt,step=step,
                           old=a,new=b,delta=x,delta_lo=y,delta_hi=z)


def drift(pairs):
    out={}
    for (name,slot),z in by(pairs,("case","slot")).items():
        rows=[t for t in z if t["contrast"].endswith("_repeat") and t["run"]!=0]
        assert len(rows)==4
        out[name,slot]=all(steady(t) and t["valid"] for t in rows)
    return out


def label(rows,stable,trio):
    t=rows[0]
    g=INDEX[t["case"]]
    fields=features(g,t["slot"],t["sm"])
    assert all(fields=={k:v[k] for k in fields} for v in rows)
    if trio:
        fields.update(metric=t["metric"],step=t["step"])
        ready=all(stable[t["case"],i] for i in range(3))
    else:
        ready=stable[t["case"],t["slot"]]
    ok=all(v["valid"] for v in rows)
    main=sorted([v for v in rows if not v["alternative"]],key=lambda x:x["run"])
    assert [v["run"] for v in main]==[0,1,2]
    assert len(rows)==3*(1 if t.get("metric")=="time" else len(variants(t["contrast"])))
    assert len({(v["run"],v["alternative"]) for v in rows})==len(rows)
    upper=max(v["delta_hi"] for v in rows if v["run"])
    lower=min(v["delta_lo"] for v in rows if v["run"])
    stats={}
    if not trio:
        stats=classify(rows)
        for key in ("old_us","new_us","ratio"):
            stats[key]=median(v[key] for v in main)
        for key in ("loss","plus2","gain","within5","safe20"):
            stats[key]=int(stats[key] and ok and ready)
    for v in main:
        stats["delta"+str(v["run"])]=v["delta"]
    stats.update(delta=median(v["delta"] for v in main),delta_lo=lower,delta_hi=upper)
    return dict(**fields,contrast=t["contrast"],old=t["old"],new=t["new"],valid=int(ok),
                stable=int(ready),alternatives=len(rows)//3,**stats,
                direction="invalid" if not ok else "unstable" if not ready else
                          "higher" if lower>2 else "lower" if upper< -2 else "unresolved")


def summarize(pairs,edge):
    stable=drift(pairs)
    summaries=[label(z,stable,False) for k,z in sorted(by(pairs,("case","slot","contrast")).items())]
    trios=[label(z,stable,True) for k,z in sorted(by(edge,("case","step","metric","contrast")).items())]
    return summaries,trios


def recovered(summary,d2):
    previous={t["case"]:t for t in d2 if t["phase"]=="both" and t["contrast"]=="fixed"}
    assert len(previous)==31
    for (name,slot),rows in sorted(by(summary,("case","slot")).items()):
        z={t["contrast"]:t for t in rows}
        assert len(rows)==len(z)==len(CONTRASTS)
        t=z["new"]
        old=previous.get(name)
        assert (old is None)==bool(t["trio"])
        def count(arm,key):
            return int(z[arm][key])
        def passes(arm):
            return count("new","loss") and count(arm,"safe20")
        yield dict(**features(INDEX[name],slot,t["sm"]),valid=t["valid"],stable=t["stable"],
                   d2_loss=int(old["loss"]) if old else None,d2_ratio=old["ratio"] if old else None,
                   new_ratio=t["ratio"],flat_ratio=z["restored"]["ratio"],short_ratio=z["shortened"]["ratio"],
                   loss=t["loss"],plus2=t["plus2"],within5=t["within5"],gain=t["gain"],
                   flat_loss=count("restored","loss"),flat_gain=count("restored","gain"),
                   flat_close=count("restored","within5"),flat_recovered=passes("restored"),
                   flat_near=t["loss"] and count("restored","within5"),
                   short_recovered=passes("shortened"),short_loss=count("shortened","loss"),
                   saved=z["repair"]["direction"],loop_cap=z["loop_cost_cap"]["direction"],
                   loop_live=z["loop_cost_live"]["direction"],duplicate_bad=int(any(
                        count(tag,key) for tag in ("base_repeat","fixed_repeat") for key in ("loss","gain"))))


def arms(report):
    for (name,slot,a),g in sorted(by(report,("case","slot","arm")).items()):
        assert len(g)==3 and {t["run"] for t in g}=={0,1,2}
        assert len({t["first"] for t in g})==len({t["second"] for t in g})==1
        assert len({(t["partial_lse"],t["partial_output"],t["output"]) for t in g})==1
        yield {k:v for k,v in g[0].items() if k not in ("run","seconds","valid")} | {
               "valid":min(v["valid"] for v in g)}


def preflight(folder):
    c,t=parse(folder,0,history(RESULTS/"review_fix"),True)
    assert not t and len(c)==825
    print("Grid preflight",len(c),"passed",sum(v["valid"] for v in c),
          "identical",sum(v["same"] and not v["final_changed"] for v in c),
          "parent",sum(v["same_old"] and not v["old_changed"] for v in c))
    assert all(v["valid"] for v in c)


def main(root=RESULTS,dest=ROOT):
    earlier=history(root/"review_fix")
    checks=[]
    signals=[]
    for r in range(3):
        c,z=parse(root/"split_grid",r,earlier)
        checks.extend(c)
        signals.extend(z)
    configs=list(arms(checks))
    assert len(checks)==2475 and len(configs)==825
    assert len(signals)==3*len(INDEX)
    runs=[row for grp in signals for row in effects(*grp)]
    adjacent=[row for grp in signals for row in edges(*grp)]
    summary,trios=summarize(runs,adjacent)
    decisions=list(recovered(summary,read(dest/"review_fix_cases.csv")))
    assert len(decisions)==55 and len(summary)==55*len(CONTRASTS)
    assert len(trios)==8*3*(len(ARMS)+len(CONTRASTS))
    for tag,data in (("checks",checks),("grids",configs),("runs",runs),("edges",adjacent),
                     ("summary",summary),("steps",trios),("recovery",decisions)):
        write_csv(dest/f"split_grid_{tag}.csv",data)
        print(tag,len(data))
    print("D2 loss, D3 loss, recovered",Counter((v["d2_loss"],v["loss"],v["flat_recovered"])
                                             for v in decisions if not v["trio"]))


if __name__=="__main__":
    cli=ArgumentParser()
    cli.add_argument("--smoke",type=Path)
    arg=cli.parse_args()
    preflight(arg.smoke) if arg.smoke else main()
