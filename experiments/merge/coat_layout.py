"""Does the larger relative speedup select the lower latency packing?"""
from collections import Counter
from fractions import Fraction as F
from itertools import product
from statistics import median
from .build import RESULTS
from .coat_checks import load
from .coat_design import MODELS,ROUNDS,LAYOUTS
from .design import read
from .graph_report import ROOT,by
from .stats import lower_rank,write_csv

VERSIONS={"parent":("old","aa"),"merge":("new","twin")}
KEYS=("model","batch","dtype")
BASES=("parent","merge","speedup")
assert lower_rank(18,20*2*2*2*2)==2


def valid(t):
    return t["finite"] and t["top"] and t["rel_l2"]<=.005


def select(x):
    # For the speedup criterion x = split time ratio / together time ratio.
    return "split" if x<1 else "together" if x>1 else "tie"


def one(matched,logits,times):
    """Return all cached batch contrasts, using fixed-point measurements."""
    nodes={x["layout"]:x for x in logits}
    assert set(nodes)==set(LAYOUTS) and len(nodes)==len(logits)
    arms=sum(VERSIONS.values(),())
    comparable=all(valid(matched["layouts"][k]) for k in arms)
    agrees=all(valid(t["reference"][k]) for t in logits for k in arms)
    peaks=[matched["layouts"][k]["rel_l2"] for k in arms]
    good=all(valid(t["parent"][k]) and t["quality"][k]["valid"] for t in logits for k in arms)
    out=dict(comparable=int(comparable and good),native=int(agrees),cross_top=int(all(matched["layouts"][k]["top"] for k in arms)),
             cross_l2=max(peaks),native_l2=max(t["reference"][k]["rel_l2"] for t in logits for k in arms))
    samples={k:[round(t*1e6) for t in v] for k,v in times["samples"].items()}
    def ratios(a,b):
        return [F(x,y) for x,y in zip(samples[a],samples[b],strict=True)]
    for layout in LAYOUTS:
        out[layout+"_aa"]=median(ratios(layout+"-aa",layout+"-old"))
    for pair in VERSIONS.values():
        for a,b in product(pair,repeat=2):
            out[a+"_"+b]=median(ratios("split-"+a,"together-"+b))
    out["speedup"]=median(y/x for x,y in zip(ratios("together-new","together-old"),
                                             ratios("split-new","split-old"),strict=True))
    return out


def classify(usable,stable,lo,hi):
    if not usable:
        return "invalid"
    if not stable:
        return "unstable"
    if hi<F(99,100):
        return "split"
    if lo>F(101,100):
        return "together"
    if lo>F(99,100) and hi<F(101,100):
        return "bounded"
    return "open"


def summarize(tags,group):
    batches=by(group,("run",))
    assert set(batches)=={(r,) for r in ROUNDS}
    assert all(sorted(t["request"] for t in v)==list(range(9)) for v in batches.values())
    def vals(r,name):
        return sorted(t[name] for t in batches[r,])
    def estimate(r,name):
        return median(vals(r,name))
    sensible=all(x["comparable"] for x in group)
    native=all(x["native"] for x in group)
    stable=all(F(100,101)<=estimate(r,layout+"_aa")<=F(101,100) for r in (1,2) for layout in LAYOUTS)
    out=dict(**tags,valid=int(sensible),native=int(native),stable=int(stable),native_misses=sum(1-x["native"] for x in group),
             cross_misses=sum(1-x["cross_top"] for x in group),cross_l2=max(x["cross_l2"] for x in group))
    for stage,pair in VERSIONS.items():
        main=pair[0]+"_"+pair[0]
        keys=[a+"_"+b for a,b in product(pair,repeat=2)]
        out[stage+"_ratio"]=median(estimate(r,main) for r in (1,2))
        for r in ROUNDS:
            out[stage+"_r"+str(r)]=estimate(r,main)
        for prefix,names in [("",keys if stage=="parent" else [main]),("control_",keys)]:
            limits=[vals(r,key) for r in (1,2) for key in names]
            pooled=[sorted(vals(1,key)+vals(2,key)) for key in names]
            for tag,x in (("",limits),("joint_",pooled)):
                lo=min(t[1] for t in x)
                hi=max(t[-2] for t in x)
                name=stage+"_"+prefix+tag
                out[name+"lo"]=lo
                out[name+"hi"]=hi
                out[name+"better"]=classify(sensible,stable,lo,hi)
        out["pick_"+stage]=select(estimate(0,main))
    out["pick_speedup"]=select(estimate(0,"speedup"))
    out["speedup_r0"]=estimate(0,"speedup")
    out["reversal"]=int({out["parent_better"],out["merge_better"]}==set(LAYOUTS))
    for basis in BASES:
        choice=out["pick_"+basis]
        for name in ("","control_","joint_","control_joint_"):
            better=out["merge_"+name+"better"]
            out[name+"use_"+basis]=("tie" if choice=="tie" else
                                      ("faster" if better==choice else "slower") if better in LAYOUTS else better)
    return out


def tables(root=RESULTS,dest=ROOT):
    records=[]
    for m,r in product(MODELS,ROUNDS):
        for (t,b),sub in load(root/"coat",m,r,root).items():
            for i in range(9):
                tag=dict(model=m,batch=b,dtype=t,run=r,request=i)
                z=[q for q in sub if q.get("request")==i]
                matched,=[q for q in z if q["kind"]=="matched"]
                logits=[q for q in z if q["kind"]=="logits"]
                time,=[q for q in z if q["kind"]=="time" and q["phase"]=="model"]
                records.append(dict(**tag,**one(matched,logits,time)))
    results=[summarize(dict(zip(KEYS,values,strict=True)),v) for values,v in by(records,KEYS).items()]
    assert len(records)==540 and len(results)==20
    original=read(dest/"coat_models.csv")
    for v in results:
        same=[t for t in original if all(t[k]==str(v[k]) for k in KEYS) and t["contrast"]=="new"]
        rel,=[t for t in same if t["layout"]=="interaction"]
        assert int(rel["stable"])==v["stable"] and abs(float(rel["ratio0"])*float(v["speedup_r0"])-1)<1e-9
        assert not v["valid"] or all(t["valid"]=="1" for t in same)
    stats=[]
    for group in ("matched","native"):
        tests=[v for v in results if group=="matched" or v["native"]]
        for basis in BASES:
            for name in ("","control_","joint_","control_joint_"):
                labels=Counter(v[name+"use_"+basis] for v in tests)
                info=dict(sample=group,basis=basis,controls=int("control" in name),joint=int("joint" in name),
                          tested=len(tests),excluded=len(results)-len(tests),reversals=sum(x["reversal"] for x in tests))
                for tag in ("faster","slower","bounded","open","unstable","invalid","tie"):
                    info[tag]=labels[tag]
                assert sum(labels.values())==len(tests)
                stats.append(info)
    return dict(requests=records,settings=results,choices=stats)


def main(root=RESULTS,dest=ROOT):
    for name,values in tables(root,dest).items():
        write_csv(dest/f"coat_layout_{name}.csv",[{k:float(v) if isinstance(v,F) else v for k,v in t.items()} for t in values])
        print("CoaT layout",name,len(values))


if __name__=="__main__":
    main()
