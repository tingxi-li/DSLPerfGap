"""Conditional effects of extra programs and reduction work using actual first-layer data."""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
from statistics import median,mean

from .backend_check import parse as backend
from .build import RESULTS
from .decode_split_check import match,parse
from .decode_split_edges import transitions,labels
from .decode_split_design import LENGTHS,MODELS,REPEATS,alter,contrasts,setting,variants
from .design import read
from .graph_report import by,ROOT
from .stats import write_csv

CELL=("model","n","copies")


def smoke(folder):
    for k in MODELS:
        captures,checks,obs=parse(folder,k,0,True)
        assert len(captures)==len(checks)==111 and not obs
        _,original,reqs,_=backend(RESULTS/"backend"/f"{k}-0.jsonl.gz",k,0)
        match(checks,reqs,original)
        print(k,len(checks),"valid",sum(t["valid"] for t in checks),
              "matched",sum(t.get("matched_m2b",0) for t in checks))


def compare(record):
    """Never subtract separately estimated times, even for the interaction."""
    samples=record["samples"]
    base={k:v for k,v in record.items() if k!="samples"}
    for name,roles in contrasts(record["n"]):
        for i,arms in enumerate(alter(name,roles)):
            trials=list(zip(*(samples[k] for k in arms),strict=True))
            signals=[x[0]-x[1]-(x[2]-x[3] if len(x)==4 else 0) for x in trials]
            ratio=median(x[0]/x[1] for x in trials) if len(roles)==2 else None
            yield dict(**base,contrast=name,reference=i,arms=" ".join(arms),delta=median(signals),
                       ratio=ratio,delta_min=min(signals),delta_max=max(signals))


def describe(group):
    assert len({v["request"] for v in group})==len(group)==5
    y=[v["ratio"] for v in group]
    gap=[v["delta"] for v in group]
    out=dict(valid=int(all(t["valid"] for t in group)),delta=median(gap),lo=min(gap),hi=max(gap))
    for k,fn in (("ratio",median),("lower",min),("upper",max)):
        out[k]=fn(y) if all(v is not None for v in y) else None
    return out


def passes(records):
    cols=(*CELL,"contrast","reference","arms","run")
    for key,g in sorted(by(records,cols).items()):
        yield dict(zip(cols,key),**describe(g))


def stable(v):
    return (v["ratio"]<=1.05 and v["ratio"]>=1/1.05) or abs(v["delta"])<.5


def direction(good,steady,lo,hi,margin):
    assert lo<=hi
    if not good:
        return "invalid"
    if not steady:
        return "unstable"
    if lo>margin:
        return "higher"
    if hi< -margin:
        return "lower"
    if lo>=-margin and hi<=margin:
        return "inside"
    return "unresolved"


def summarize(processes):
    for key,rows in sorted(by(processes,CELL).items()):
        settings=dict(zip(CELL,key))
        drift=[z for z in rows if z["contrast"] in ("old_dup","new_dup") and z["run"]]
        assert len(drift)==4
        steady=all(stable(v) for v in drift)
        lookup=by(rows,("contrast",))
        for name,roles in contrasts(settings["n"]):
            terms=lookup[name,]
            assert len(terms)==3*len(alter(name,roles))
            good=all(t["valid"] for t in terms)
            held=[v for v in terms if v["run"]]
            lo=min(t["lo"] for t in held)
            hi=max(t["hi"] for t in held)
            z=sorted([v for v in terms if v["reference"]==0],key=lambda v:v["run"])
            first,a,b=z
            assert (first["run"],a["run"],b["run"])==(0,1,2)
            out=dict(**settings,contrast=name,arms=" ".join(roles),valid=int(good),stable=int(steady),
                     control_us=max(abs(v["delta"]) for v in drift),
                     control_ratio=max(max(v["ratio"],1/v["ratio"]) for v in drift),
                     delta=(a["delta"]+b["delta"])/2,lo=lo,hi=hi,delta0=first["delta"],
                     delta1=a["delta"],delta2=b["delta"],sign=direction(good,steady,lo,hi,0),
                     half=direction(good,steady,lo,hi,.5))
            if len(roles)==2:
                low=min(t["lower"] for t in held)
                high=max(t["upper"] for t in held)
                out.update(ratio=(a["ratio"]+b["ratio"])/2,ratio_lo=low,ratio_hi=high,
                           relative="invalid" if not good else "unstable" if not steady else
                             "slower" if low>1.20 else "faster" if high<1/1.10 else "other")
            yield out


def times(records,summaries):
    common={tuple(u[k] for k in CELL):u for u in summaries if u["contrast"]=="change"}
    for key,rows in sorted(by(records,CELL).items()):
        config=dict(zip(CELL,key))
        terms=common[key]
        for arm in variants(config["n"]):
            duration=[(v["run"],median(v["samples"][arm])) for v in rows]
            assert Counter(i for i,_ in duration)=={0:5,1:5,2:5}
            sessions=[median(d for i,d in duration if i==r) for r in range(3)]
            safe=[v for i,v in duration if i>0]
            yield dict(**config,arm=arm,**setting(config["n"],arm),valid=terms["valid"],stable=terms["stable"],
                       us0=sessions[0],us1=sessions[1],us2=sessions[2],us=mean(sessions[1:]),
                       lo=min(safe),hi=max(safe))


def main(root=RESULTS,folder=ROOT):
    frames,proofs,timed=[],[],[]
    for k in MODELS:
        for r in range(3):
            c,p,z=parse(root/"decode_split",k,r)
            frames.extend(c)
            proofs.extend(p)
            timed.extend(z)
    match(proofs,read(folder/"backend_requests.csv"),read(folder/"backend_checks.csv"))
    assert len(timed)==len(LENGTHS)*len(MODELS)*len(REPEATS)*3*5
    assert len(proofs)==len(frames)*5==3330
    assert sum(t.get("matched_m2b",0) for t in proofs)==(7*5+3*3)*2*15
    pairs=[v for t in timed for v in compare(t)]
    sessions=list(passes(pairs))
    cells=list(summarize(sessions))
    timing=list(times(timed,cells))
    assert len(timing)==2*len(frames)//3
    edges=list(transitions(timed,proofs))
    steps=list(labels(edges,cells,direction))
    assert len(steps)==144
    assert len(cells)==sum(len(list(contrasts(n))) for n in LENGTHS)*len(MODELS)*len(REPEATS)
    for key,rows in (("launches",frames),("checks",proofs),("pairs",pairs),("runs",sessions),
                     ("summary",cells),("times",timing),("edges",edges),("steps",steps)):
        write_csv(folder/f"decode_split_{key}.csv",rows)
        print(key,len(rows))
    print(Counter((v["contrast"],v["sign"]) for v in cells if v["copies"]==16))


if __name__=="__main__":
    cli=ArgumentParser()
    cli.add_argument("--smoke",type=Path)
    args=cli.parse_args()
    smoke(args.smoke) if args.smoke else main()
