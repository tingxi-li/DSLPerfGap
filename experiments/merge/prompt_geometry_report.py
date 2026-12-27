"""8K. Signed and multiplicative contrasts with matching numerical attention."""
from argparse import ArgumentParser
from itertools import product
from pathlib import Path
from statistics import median
import numpy as np

from .build import RESULTS
from .graph_report import ROOT,by
from .prompt_geometry_check import parse
from .prompt_geometry_design import ARMS,CELLS,DUP,JOBS,NEW,OLD,WIDTHS
from .review_fix_report import classify
from .stats import interval,pair,write_csv

PAIRS={"old_dup":("old","aa"),"new_dup":("new","bb"),"change":("old","new"),
       "row":("old","m64"),"unroll":("old","u1"),"joint":("old","m64u1"),
       "vs_row":("m64","new"),"vs_unroll":("u1","new"),"vs_joint":("m64u1","new"),
       "causal":("new","skip"),"k":("new","key"),"v":("new","value"),
       "kv":("new","both"),"all":("new","bound"),"causal_const":("both","bound"),
       "k_given_v":("value","both"),"v_given_k":("key","both"),"kv_given_skip":("skip","bound"),
       **{"vs_old_"+s:("old",s) for s in NEW if s not in DUP.values() and s!="new"}}
TERMS={"stride":("both","key","value","new"),"bound":("bound","skip","both","new"),
       "old_params":("m64u1","m64","u1","old")}


def choose(arms,dup=False):
    return list(product(*[(s,DUP[s]) if s in DUP and not dup else (s,) for s in arms]))


def identity(row):
    return dict(case=row["case"],length=row["length"],heads=row["heads"],kv=row["kv"],
                grouping=row["ratio"])


def stamp(common,d,k,index,values):
    return dict(**identity(common),d=d,contrast=k,alternative=index,run=common["run"],
                arms=" ".join(values))


def measures(common,t):
    for d in WIDTHS:
        for k,options in PAIRS.items():
            for i,(a,b) in enumerate(choose(options,k.endswith("_dup"))):
                x=stamp(common,d,k,i,(a,b))
                yield dict(**x,**pair(t[d,a],t[d,b]))
    for a in ARMS:
        if a not in DUP.values():
            for i,(lo,hi) in enumerate(choose((a,a))):
                x=stamp(common,0,"width_"+a,i,(lo,hi))
                yield dict(**x,**pair(t[64,lo],t[128,hi]))


def signed(v):
    m,l,h=interval(v)
    return dict(delta=m,delta_lo=l,delta_hi=h)


def interactions(common,t):
    y={k:np.array(v) for k,v in t.items()}
    for d in WIDTHS:
        for k,terms in TERMS.items():
            for i,v in enumerate(choose(terms)):
                a,b,c,f=(y[d,e] for e in v)
                yield dict(**stamp(common,d,k,i,v),**signed((a-b)-(c-f)))
    for i,v in enumerate(choose(("new","old","new","old"))):
        a,b,c,f=[y[d,z] for d,z in zip((128,128,64,64),v,strict=True)]
        raw=(a/b)/(c/f)
        center,lo,hi=interval(raw)
        assert np.allclose((a/c)/(b/f),raw,rtol=1e-13,atol=0)
        yield dict(**stamp(common,0,"width",i,v),**signed((a-b)-(c-f)),
                   ratio=center,lo=lo,hi=hi)


def consistent(rows):
    drift=[r for r in rows if r["contrast"].endswith("_dup") and r["run"]]
    assert len(drift)==8
    return all(1/1.05<=r["ratio"]<=1.05 or abs(r["delta"])<2 for r in drift)


def summarize(runs,steady,kind):
    for (case,d,k),g in sorted(by(runs,("case","d","contrast")).items()):
        primary=sorted([z for z in g if z["alternative"]==0],key=lambda u:u["run"])
        assert [s["run"] for s in primary]==[0,1,2]
        row=primary[0]
        assert len(g)==3*len({t["alternative"] for t in g})==len({(t["run"],t["arms"]) for t in g})
        base={f:row[f] for f in ("case","length","heads","kv","grouping","d","contrast","arms")}
        ok=steady[case]
        stats={}
        if kind=="ratio":
            stats=classify(g)
            for tag in ("new_us","old_us"):
                stats[tag]=median(t[tag] for t in primary)
            for tag in ("gain","loss","within5","plus2","safe20"):
                stats[tag]=stats[tag] and int(ok)
        elif k=="width":
            stats["lo"]=min(t["lo"] for t in g if t["run"])
            stats["hi"]=max(t["hi"] for t in g if t["run"])
        if "ratio" in row:
            stats["ratio"]=median(t["ratio"] for t in primary)
        for r,z in enumerate(primary):
            stats["delta"+str(r)]=z["delta"]
        low=min(t["delta_lo"] for t in g if t["run"])
        high=max(t["delta_hi"] for t in g if t["run"])
        stats.update(delta=median(t["delta"] for t in primary),delta_lo=low,delta_hi=high)
        yield dict(**base,stable=int(ok),alternatives=len(g)//3,**stats,
                   sign="unstable" if not ok else "higher" if low>0 else "lower" if high<0 else "unresolved")


def paired(answers,terms):
    ix={(v["case"],v["d"],v["contrast"]):v for v in answers}
    for v in terms:
        if v["contrast"]!="width":
            continue
        c=v["case"]
        label=lambda d,k:ix[c,d,k]
        row={k:v[k] for k in ("case","length","heads","kv","grouping","stable")}
        for d in WIDTHS:
            x=label(d,"change")
            for tag in ("new_us","old_us","ratio","loss","gain","plus2","lower","upper"):
                name={"lower":"lo","upper":"hi"}.get(tag,tag)
                row[tag+str(d)]=x[name]
        for arm in ("old","new","u1","m64","m64u1","skip","both","bound"):
            row["width_"+arm]=label(0,"width_"+arm)["ratio"]
        yield dict(**row,relative=v["ratio"],lower=v["lo"],upper=v["hi"],
                   absolute_us=v["delta"],lo_us=v["delta_lo"],hi_us=v["delta_hi"])


def preflight(folder):
    checks,t,_=parse(folder,0,True)
    assert not t and len(checks)==384
    print("Prompt geometry",len(checks),"checks",sum(t["valid"] for t in checks),
          "valid",sum(t["exact"] for t in checks),"same endpoint")
    assert all(v["valid"] for v in checks)


def main(root=RESULTS,dest=ROOT):
    checks=[]
    obs=[]
    inputs=[]
    for r in range(3):
        c,z,u=parse(root/"prompt_geometry",r)
        checks.extend(c)
        obs.extend(z)
        inputs.append(u)
    assert all(len({m[n][1] for m in inputs})==3 for n in inputs[0])
    approved={key[0] for key,g in by(checks,("case",)).items() if min(v["valid"] for v in g)}
    runs=[row for fields,t in obs if fields["case"] in approved for row in measures(fields,t)]
    cells=[row for fields,t in obs if fields["case"] in approved for row in interactions(fields,t)]
    groups=by(runs,("case",))
    stable={key[0]:consistent(g) for key,g in groups.items()}
    analysis=list(summarize(runs,stable,"ratio"))
    delta=list(summarize(cells,stable,"interaction"))
    joins=list(paired(analysis,delta))
    assert len(approved)==len(joins)
    assert len(checks)==3*len(CELLS)*len(JOBS)
    assert len(delta)==len(approved)*(2*len(TERMS)+1)
    for k,z in (("checks",checks),("runs",runs),("interactions",cells),("summary",analysis),
                ("effects",delta),("width",joins)):
        write_csv(dest/f"prompt_geometry_{k}.csv",z)
        print(k,len(z))
    print("Cases",len(approved),"stable",sum(stable.values()),"of",len(CELLS))


if __name__=="__main__":
    cli=ArgumentParser()
    cli.add_argument("--smoke",type=Path)
    args=cli.parse_args()
    preflight(args.smoke) if args.smoke else main()
