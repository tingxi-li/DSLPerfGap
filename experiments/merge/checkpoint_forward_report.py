"""K2e. Interactions evaluated on within-block differences, by model."""
from argparse import ArgumentParser
from pathlib import Path
from statistics import median,mean

import numpy as np

from .build import RESULTS
from .checkpoint_forward_check import parse
from .checkpoint_forward_design import ARMS,LAYOUTS,PAIRS,frame
from .flat_assets import REPS
from .flat_results import direction
from .graph_report import ROOT,by
from .stats import pair,interval,write_csv
from .zoo_report import percentile


def trials(tags,values):
    raw={k:np.asarray(v) for k,v in values.items()}
    for mode in LAYOUTS:
        for a,b in PAIRS:
            name=mode+"_"+a
            change=mode+"_"+b
            yield dict(**tags,layout=mode,base=a,arm=b,**pair(raw[name],raw[change]))
    for a,b in PAIRS:
        delta=lambda m:raw[m+"_"+b]-raw[m+"_"+a]
        point,low,high=interval(delta("payload")-delta("reg"))
        yield dict(**tags,layout="interaction",base=a,arm=b,delta=point,delta_lo=low,delta_hi=high)


def summarize(rows,cols):
    for name,g in sorted(by(rows,("model","run","layout","base","arm")).items()):
        assert sorted(t["request"] for t in g)==list(range(REPS))
        q=dict(zip(("model","run","layout","base","arm"),name))
        q["valid"]=min(t["valid"] for t in g)
        for k in cols:
            if k in g[0]:
                v=percentile([t[k] for t in g])
                q[k]=v["ratio"]
                q[k+"_lo"]=v["lo"]
                q[k+"_hi"]=v["hi"]
        yield q


def results(runs):
    for (name,),points in sorted(by(runs,("model",)).items()):
        q=frame()[name]
        dup=[t for t in points if t["layout"] in LAYOUTS and t["run"] and t["arm"]=="aa"]
        assert len(dup)==4
        worst=max(abs(t["ratio"]-1) for t in dup)
        stable=int(worst<.01)
        valid=min(t["valid"] for t in points)
        for (mode,a,b),group in sorted(by(points,("layout","base","arm")).items()):
            zero,x,y=sorted(group,key=lambda t:t["run"])
            assert (zero["run"],x["run"],y["run"])==(0,1,2)
            z=dict(model=name,**q,layout=mode,base=a,arm=b,valid=valid,aa_worst=worst,stable=stable)
            for k in ("delta","ratio","old_us","new_us"):
                if k not in zero:
                    continue
                z.update({k:mean([x[k],y[k]]),k+"_lo":min(x[k+"_lo"],y[k+"_lo"]),
                          k+"_hi":max(x[k+"_hi"],y[k+"_hi"]),
                          k+"0":zero[k],k+"1":x[k],k+"2":y[k]})
            if mode!="interaction":
                z["direction"]=direction(valid,stable,z["ratio_lo"],z["ratio_hi"])
            else:
                z["direction"]=("ineligible" if not valid else "unstable" if not stable else
                                "higher" if z["delta_lo"]>0 else "lower" if z["delta_hi"]<0 else "unresolved")
                if a=="old" and b=="new":
                    z["expected"]="higher" if q["payload"]>q["reg"] else "lower"
                    z["match"]=int(z["expected"]==z["direction"])
            yield z


def preflight(folder):
    g,c,t=parse(RESULTS,folder,0,True)
    assert len(g)==len(c)==len(frame())*len(ARMS) and not t
    print("Checkpoint forward",len(c),"valid",sum(z["valid"] for z in c),"same top",sum(z["top"] for z in c))
    for q in g:
        if q["arm"].endswith("_new"):
            print(q["model"],q["layout"],q["exposed"],q["changed"],q["other_same"])


def audit(root,observations):
    for k in frame():
        for r in range(3):
            g=[z for z in observations if z["model"]==k and z["run"]==r]
            assert len(g)==len(ARMS)*REPS
            # Match the original preprocessed images from the corresponding B=1 trial.
            from .stats import data
            prior=data(root/"family"/f"{k}-{r}.jsonl.gz")
            hashes={z["request"]:z["sha"] for z in prior if z["kind"]=="output" and z["batch"]==1}
            assert len(hashes)==REPS and all(hashes[z["request"]]==z["input"] for z in g)


def main(root=RESULTS,dest=ROOT):
    graphs=[]
    checks=[]
    inputs=[]
    for r in range(3):
        g,c,t=parse(root,root/"checkpoint_forward",r)
        graphs.extend(g)
        checks.extend(c)
        inputs.extend(t)
    audit(root,checks)
    blocks=[a for q,values in inputs for a in trials(q,values)]
    runs=list(summarize(blocks,("ratio","delta","old_us","new_us")))
    effects=list(results(runs))
    assert len(graphs)==3*len(frame())*len(ARMS)
    assert len(effects)==len(frame())*3*len(PAIRS)
    assert len(blocks)==len(runs)*REPS==len(effects)*3*REPS
    for label,x in (("graphs",graphs),("checks",checks),("requests",blocks),("runs",runs),("effects",effects)):
        write_csv(dest/f"checkpoint_forward_{label}.csv",x)
        print(label,len(x))
    print("Interaction",[(x["model"],x["direction"],x["expected"]) for x in effects if "expected" in x])


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("--smoke",type=Path)
    a=p.parse_args()
    preflight(a.smoke) if a.smoke else main()
