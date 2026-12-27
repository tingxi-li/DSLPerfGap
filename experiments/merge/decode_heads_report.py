"""M2e. Paired attribution at fixed mathematical content and varying head counts."""
from argparse import ArgumentParser
from collections import Counter,defaultdict
from itertools import product
from pathlib import Path
from statistics import mean,median

from .build import RESULTS
from .decode_heads_check import match,parse
from .decode_heads_design import (ARMS,BLOCKS,COUNTS,DUP,LAYOUTS,LENGTHS,MENU,MODEL,
                                  SHAPES,WIDTHS,Shape)
from .decode_split_check import parse as previous
from .decode_split_report import direction,stable
from .design import read
from .graph_report import ROOT,by
from .stats import write_csv

A,B,C,D="g4r4","g4r64","g64r4","g64r64"


def effects():
    yield "balance",(C,B)
    yield "grid_at4",(C,A)
    yield "grid_at64",(D,B)
    yield "read_at4",(B,A)
    yield "read_at64",(D,C)
    yield "interaction",(D,B,C,A)
    yield "joint",(D,A)
    yield "low_dup",("aa",A)
    yield "high_dup",("bb",D)
    for g in (4,8,16,32):
        yield "grid_"+str(g),(f"g{2*g}r64",f"g{g}r64")


def variants(key,terms):
    choices=[(x,DUP[x]) if x in DUP and not key.endswith("_dup") else (x,) for x in terms]
    return list(product(*choices))


def changes():
    for mode in LAYOUTS:
        def name(k,d,h=16):
            return Shape(mode,h,k,d).name
        yield "query",name(2,64,14),name(2,64)
        yield "combined",name(2,64,14),name(8,128)
        for d in WIDTHS:
            for a,b in ((2,4),(4,8),(2,8)):
                yield "kv",name(a,d),name(b,d)
        for k in COUNTS:
            yield "width",name(k,64),name(k,128)
    for x in SHAPES.values():
        if x.layout=="compact":
            yield "layout",x.name,Shape("fixed",x.h,x.k,x.d).name


def within(measurements):
    """Compare arms at their matching positions in all 31 sweeps."""
    for t in measurements:
        block=t["samples"]
        fields={k:t[k] for k in ("n","run","request","doc")}
        for code,c in SHAPES.items():
            data={a:block[code,a] for a in ARMS}
            assert all(len(z)==BLOCKS for z in data.values())
            valid=int(t["valid"][code])
            for label,group in effects():
                for alt,arms in enumerate(variants(label,group)):
                    trials=list(zip(*(data[k] for k in arms),strict=True))
                    delta=[x[0]-x[1]-(x[2]-x[3] if len(x)==4 else 0) for x in trials]
                    yield dict(**fields,**c.coordinates(),contrast=label,reference=alt,
                               arms=" ".join(arms),valid=valid,delta=median(delta),lo=min(delta),hi=max(delta),
                               ratio=median(x[0]/x[1] for x in trials) if len(arms)==2 else None)


def across(measurements):
    """Compare T(64,4)-T(4,64) across two shapes in each complete sweep."""
    for t in measurements:
        block=t["samples"]
        fields={k:t[k] for k in ("n","run","request","doc")}
        for axis,u,v in changes():
            seq=[(x-y)-(a-b) for a,b,x,y in zip(block[u,C],block[u,B],block[v,C],block[v,B],strict=True)]
            yield dict(**fields,axis=axis,source=u,target=v,valid=min(t["valid"][u],t["valid"][v]),
                       delta=median(seq),lo=min(seq),hi=max(seq))


def summarize(blocks):
    """Average of confirming medians. Range includes all requests and duplicate choices."""
    good=min(t["valid"] for t in blocks)
    study=by(blocks,("run","reference"))
    assert set(t for t,i in study)=={0,1,2}
    for g in study.values():
        assert len(g)==len({v["doc"] for v in g})==len({v["request"] for v in g})==5
    assert len(study)==3*len({i for t,i in study})
    stats=[median(t["delta"] for t in study[r,0]) for r in range(3)]
    held=[v["delta"] for v in blocks if v["run"]]
    return dict(delta=mean(stats[1:]),delta0=stats[0],delta1=stats[1],delta2=stats[2],
                lo=min(held),hi=max(held),valid=good,alternatives=len(study)//3)


def status(values,steady):
    fields=values["valid"],steady,values["lo"],values["hi"]
    return dict(**values,stable=int(steady),sign=direction(*fields,0),half=direction(*fields,.5))


def labels(pairs,combos):
    controls={}
    summary=[]
    gaps=[]
    for (n,code),g in sorted(by(pairs,("n","code")).items()):
        grouped=by(g,("contrast",))
        dup=[]
        for tag in ("low_dup","high_dup"):
            groups=by(grouped[tag,],("run",))
            for r in (1,2):
                block=groups[r,]
                dup.append({k:median(t[k] for t in block) for k in ("ratio","delta")})
        controls[n,code]=ok=all(stable(t) for t in dup)
        for label,arms in effects():
            z=grouped[label,]
            assert len(z)==15*len(variants(label,arms))
            summary.append(dict(n=n,**SHAPES[code].coordinates(),contrast=label,
                                drift_us=max(abs(t["delta"]) for t in dup),
                                drift_ratio=max(max(t["ratio"],1/t["ratio"]) for t in dup),
                                **status(summarize(z),ok)))
    for key,values in sorted(by(combos,("n","axis","source","target")).items()):
        n,axis,u,v=key
        assert len(values)==15
        rows=[dict(t,reference=0) for t in values]
        gaps.append(dict(n=n,axis=axis,source=u,target=v,
                         **status(summarize(rows),controls[n,u] and controls[n,v])))
    return summary,gaps


def durations(measurements,cells):
    controls={(t["n"],t["code"]):t for t in cells if t["contrast"]=="balance"}
    for (n,),items in sorted(by(measurements,("n",)).items()):
        for code,arm in MENU:
            center=controls[n,code]
            g,r=ARMS[arm]
            streams=defaultdict(list)
            for t in items:
                streams[t["run"]].append(median(t["samples"][code,arm]))
            assert sorted(streams)==[0,1,2] and all(len(v)==5 for v in streams.values())
            a,b,c=[median(streams[j]) for j in range(3)]
            held=streams[1]+streams[2]
            yield dict(n=n,**SHAPES[code].coordinates(),arm=arm,g=g,r=r,valid=center["valid"],
                       stable=center["stable"],us=mean((b,c)),us0=a,us1=b,us2=c,lo=min(held),hi=max(held))


def preflight(folder):
    frames,checks,empty=parse(folder,0,True)
    assert not empty and len(frames)==len(LENGTHS)*len(MENU)==378
    _,original,_=previous(RESULTS/"decode_split",MODEL,0)
    match(checks,original)
    assert len(checks)==len(SHAPES)*len(LENGTHS)==42
    print("Matched",sum(t["matched"] for t in checks),"valid",sum(t["valid"] for t in checks),
          "exact",sum(t["projected_exact"] for t in checks))
    bad=[t for t in checks if not (t["valid"] and t["anchor_valid"])]
    for t in bad:
        print(t["code"],t["n"],t["parent_l2"],t["reference_l2"],t["before"],t["after"])
    assert not bad


def main(root=RESULTS,dest=ROOT):
    frames,checks,signals=[],[],[]
    for r in range(3):
        a,b,c=parse(root/"decode_heads",r)
        frames.extend(a)
        checks.extend(b)
        signals.extend(c)
    match(checks,read(dest/"decode_split_checks.csv"))
    assert len(signals)==45 and len(checks)==630 and len(frames)==1134
    assert sum(q["matched"] for q in checks)==630
    anchor={(v["n"],v["run"],v["request"]):v["anchor_valid"] for v in checks}
    assert len(anchor)==45
    for t in signals:
        if not anchor[t["n"],t["run"],t["request"]]:
            for code in t["valid"]:
                t["valid"][code]=0
    pairs=list(within(signals))
    combos=list(across(signals))
    cells,gaps=labels(pairs,combos)
    times=list(durations(signals,cells))
    assert len(gaps)==len(LENGTHS)*len(list(changes()))==87
    assert len(cells)==len(LENGTHS)*len(SHAPES)*len(list(effects()))==546
    assert len(times)==len(LENGTHS)*len(MENU)
    for name,values in (("launches",frames),("checks",checks),("pairs",pairs),("changes",combos),
                        ("summary",cells),("crossed",gaps),("times",times)):
        write_csv(dest/f"decode_heads_{name}.csv",values)
        print(name,len(values))
    print(Counter((v["k"],v["d"],v["sign"]) for v in cells if v["contrast"]=="balance"))


if __name__=="__main__":
    cli=ArgumentParser()
    cli.add_argument("--smoke",type=Path)
    opts=cli.parse_args()
    preflight(opts.smoke) if opts.smoke else main()
