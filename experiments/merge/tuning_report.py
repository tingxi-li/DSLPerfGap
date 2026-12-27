"""Attribute apparent control differences to package versus thread configuration."""
from argparse import ArgumentParser
from itertools import product
from pathlib import Path
from statistics import mean,median

from .backend_report import valid_direction
from .build import RESULTS
from .design import read
from .graph_report import ROOT,by
from .stats import pair,write_csv
from .tuning_check import parse
from .tuning_design import MODELS,WARPS,decode,pairs
from .zoo_report import percentile


def preflight(folder):
    for m in MODELS:
        f,c,z,e=parse(folder/f"{m}-0.jsonl.gz",m,0,True)
        assert len(f)==len(c)==3*2*9 and not z
        print(m,"same warp mismatches",sum(1-v["same"] for v in c),
              "invalid",sum(1-v["valid"] for v in c),"layer changes",
              sum(v["output_diffs"]>0 for v in e))


def options(arm):
    name,w=decode(arm)
    return (arm,"aa"+str(w)) if name=="old" else (arm,)


def measured(entry):
    s=entry["samples"]
    for first,last in pairs():
        left,right=(str(decode(v)[1]) for v in (first,last))
        drift=[]
        involved={first,last}
        for w in sorted({left,right}):
            label,dup="old"+w,"aa"+w
            involved.update((label,dup))
            noise=pair(s[label],s[dup])
            drift.append((noise["ratio"],noise["delta"]))
        for a,b in product(options(first),options(last)):
            signal=pair(s[a],s[b])
            yield dict(**{k:v for k,v in entry.items() if k not in ("samples","valid")},start=first,end=last,
                       a=a,b=b,valid=int(all(entry["valid"][k] for k in involved)),ratio=signal["ratio"],
                       delta=signal["delta"],old_us=signal["old_us"],new_us=signal["new_us"],
                       first_aa=drift[0][0],last_aa=drift[-1][0],first_delta=drift[0][1],last_delta=drift[-1][1])


def values(z):
    out={}
    assert len(z)==5 and len({q["request"] for q in z})==5
    for metric in ("ratio","delta","old_us","new_us"):
        summary=percentile([v[metric] for v in z])
        out[metric]=summary["ratio"]
        out[metric+"_lo"]=summary["lo"]
        out[metric+"_hi"]=summary["hi"]
    out["valid"]=min(x["valid"] for x in z)
    ok=True
    for pos in ("first","last"):
        ratio=median(x[pos+"_aa"] for x in z)
        delta=median(x[pos+"_delta"] for x in z)
        out[pos+"_drift"]=ratio
        ok&=(abs(ratio-1)<.01 if z[0]["phase"]=="full" else 1/1.05<=ratio<=1.05 or abs(delta)<2)
    out["stable"]=int(ok)
    return out


def label(z):
    main=[u for u in z if u["a"]==u["start"] and u["b"]==u["end"] and u["run"]!=0]
    assert len(main)==2
    kept=[u for u in z if u["run"]!=0]
    assert len(kept)==len(options(z[0]["start"]))*len(options(z[0]["end"]))*2
    a=min(u["ratio_lo"] for u in kept)
    b=max(u["ratio_hi"] for u in kept)
    good=min(u["valid"] for u in z)
    stable=min(u["stable"] for u in kept)
    low,high=(.99,1.01) if z[0]["phase"]=="full" else (1/1.10,1.20)
    return dict(valid=good,stable=stable,lo=a,hi=b,direction=valid_direction(stable,good,a,b,low,high),
                **{k:mean(t[k] for t in main) for k in ("ratio","delta","old_us","new_us")})


def summarize(table):
    keys=("model","n","phase","start","end")
    cols=(*keys,"a","b","run")
    processes=[dict(zip(cols,k),**values(g)) for k,g in sorted(by(table,cols).items())]
    terms=[dict(zip(keys,k),**label(g)) for k,g in sorted(by(processes,keys).items())]
    assert len(terms)==len(MODELS)*3*2*len(list(pairs()))
    return processes,terms


def compare(z,edges):
    p=("model","n")
    for (m,n),g in sorted(by(z,p).items()):
        full=[u for u in g if u["phase"]=="full"]
        for w in WARPS:
            same=[x for x in full if x["warps"]==w]
            graph=[x for x in edges if (x["model"],x["n"],x["start"],x["end"])==
                   (m,n,"old"+str(w),"new"+str(w))]
            shifts=[x for x in edges if (x["model"],x["n"],x["start"],x["end"])==
                    (m,n,"old4","old"+str(w))]
            assert len(same)==45 and len(graph)==15 and len(shifts)==15*int(w!=4)
            change=[x for x in same if x["arm"]=="old"+str(w)]
            touched=[t for t in shifts if t["output_diffs"]]
            assert len(change)==15
            yield dict(model=m,n=n,warps=w,requests=len(change),same_fail=sum(1-t["same"] for t in same),
                       invalid=sum(1-t["valid"] for t in same),
                       matched_trace_changes=sum(bool(t["input_diffs"] or t["output_diffs"]) for t in graph),
                       different_layers=len(touched),different_logits=sum(1-t["exact4"] for t in change),
                       different_top=sum(not t["top4"] for t in change),
                       min_layer=min((t["first_output"] for t in touched),default=None),
                       max_layer=max((t["first_output"] for t in touched),default=None),
                       max_rel=max((t["rel4"] for t in change if t["rel4"] is not None),default=None))


def link(dest,frames,checks):
    original=read(dest/"backend_checks.csv")
    keys=("model","index","run","request","phase")
    old={tuple(t[k] for k in keys):t for t in original if t["pr"]=="3465" and not int(t["active"])
         and t["arm"]=="old"}
    target=[q for q in checks if q["arm"]=="old4"]
    assert len(old)==len(target)==180
    for t in target:
        a=old[tuple(str(t[k]) for k in keys)]
        assert t["doc"]==a["doc"] and t["reference"]==a["reference"]
        t["same_primary"]=int(t["output"]==a["output"])
    # Hold the unchanged operator fixed in every M2b run, including pre-amendment Qwen3.
    # The launch table is per graph. Activity lives on the five per-request
    # check rows for that graph and must agree before we join it.
    ident=("model","pr","run","index","phase","arm")
    flags={}
    for row in original:
        key=tuple(row[x] for x in ident)
        assert flags.setdefault(key,row["active"])==row["active"]
    used=set()
    for v in read(dest/"backend_launches.csv"):
        key=tuple(v[x] for x in ident)
        if v["pr"]!="3465" or int(flags[key]) or v["arm"]=="stock":
            continue
        assert key not in used
        used.add(key)
        import json
        launch,=[z for z in json.loads(v["launch"]) if z.startswith("paged/")]
        assert launch.split("/")[-2]=="128"
    assert len(used)==180 and len(frames)==324


def main(root=RESULTS,dest=ROOT):
    out=[[],[],[],[]]
    for r in range(3):
        for k in MODELS:
            groups=parse(root/"tuning"/f"{k}-{r}.jsonl.gz",k,r)
            for total,s in zip(out,groups,strict=True):
                total.extend(s)
    frames,checks,stats,edges=out
    link(dest,frames,checks)
    timings=[y for v in stats for y in measured(v)]
    process,cells=summarize(timings)
    totals=list(compare(checks,edges))
    for suffix,values in (("launches",frames),("checks",checks),("layers",edges),("pairs",timings),
                          ("runs",process),("summary",cells),("identity",totals)):
        write_csv(dest/f"tuning_{suffix}.csv",values)
        print(suffix,len(values))


if __name__=="__main__":
    cli=ArgumentParser()
    cli.add_argument("--smoke",type=Path)
    a=cli.parse_args()
    preflight(a.smoke) if a.smoke else main()
