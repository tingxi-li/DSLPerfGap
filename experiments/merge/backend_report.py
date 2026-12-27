"""M2b. Matched attention-path effects in real Qwen forwards, CPU audit."""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
from statistics import mean,median

from .backend_check import contrasts,parse
from .backend_design import LABELS,MODELS,REPS,verify
from .build import RESULTS
from .graph_report import ROOT,by
from .stats import write_csv
from .zoo_report import percentile

ID=("model","index","pr")
EDGE={(3465,"prefill"):((63,64),(64,65),(127,128),(128,129)),(3510,"decode"):((64,65),)}


def preflight(folder):
    verify()
    for k in MODELS:
        graph,tests,ids,pairs=parse(folder/f"{k}-0.jsonl.gz",k,0,True)
        assert not pairs and len(graph)==len(tests)
        print("Backend",k,len(ids),len(tests),sum(not t["valid"] for t in tests))


def verify_tokens(ids):
    for g in by(ids,("model","run","request","n")).values():
        assert len({s["token_digest"] for s in g})==len({s["doc"] for s in g})==1
    for g in by(ids,("model","run","request","n","q")).values():
        assert all(len({s[k] for s in g})==1 for k in ("prefix","history","inputs"))


def audit(graph,tests,ids,pairs):
    jobs=verify()
    assert len(graph)==len(jobs)*3*sum(map(len,LABELS.values()))
    assert len(tests)==len(graph)*REPS and len(ids)==len(jobs)*3*REPS
    assert len(pairs)==len(ids)*sum(len(contrasts(x)) for x in LABELS)
    for g in by(graph,(*ID,"phase","arm")).values():
        assert len(g)==3 and len({v["launch"] for v in g})==1
    tasks={(t["model"],t["index"]):t for t in jobs}
    for w in (tests,ids,pairs):
        for item in w:
            item.update(tasks[item["model"],item["index"]])
    verify_tokens(ids)
    for g in by(tests,("model","run","request","n","q","phase")).values():
        assert len({s["reference"] for s in g})==1
    return tasks


def valid_direction(stable,ok,lo,hi,minimum,maximum):
    if not ok:
        return "invalid"
    if not stable:
        return "unstable"
    if hi<minimum:
        return "faster"
    if lo>maximum:
        return "slower"
    if lo>=minimum and hi<=maximum:
        return "inside"
    return "unresolved"


def collect(q,g):
    v=g[0]
    assert len(g)==REPS and {x["request"] for x in g}==set(range(REPS))
    y=dict(**q,phase=v["phase"],base=v["base"],arm=v["arm"],run=v["run"],
           valid=min(t["valid"] for t in g),pred=min(t["pred"] for t in g),exact=min(t["exact"] for t in g))
    for k in ("delta","ratio","old_us","new_us","aa","aa_delta"):
        z=percentile([t[k] for t in g])
        y.update({k:z["ratio"],k+"_lo":z["lo"],k+"_hi":z["hi"]})
    y["stable"]=int(abs(y["aa"]-1)<.01 if y["phase"]=="full" else
                    (1/1.05<=y["aa"]<=1.05 or abs(y["aa_delta"])<2))
    return y


def reduce_runs(q,g):
    a,b,c=sorted(g,key=lambda v:v["run"])
    assert [t["run"] for t in (a,b,c)]==[0,1,2]
    t=dict(**q,phase=a["phase"],base=a["base"],arm=a["arm"],
           valid=min(z["valid"] for z in g),pred=min(z["pred"] for z in g),exact=min(z["exact"] for z in g),
           stable=min(b["stable"],c["stable"]),aa_worst=max(abs(x["aa"]-1) for x in (b,c)))
    for key in ("delta","ratio","old_us","new_us","aa"):
        t[key]=mean([b[key],c[key]])
        t[key+"_lo"]=min(b[key+"_lo"],c[key+"_lo"])
        t[key+"_hi"]=max(b[key+"_hi"],c[key+"_hi"])
        for v in (a,b,c):
            t[key+str(v["run"])]=v[key]
    full=t["phase"]=="full"
    for attr,low,high in (("direction",.99 if full else 1/1.10,1.01 if full else 1.20),
                          ("two",.98,1.02),("prediction",.99,1.01)):
        if attr!="direction" and not full:
            continue
        ok=t["valid"] if attr!="prediction" else t["pred"]
        t[attr]=valid_direction(t["stable"],ok,t["ratio_lo"],t["ratio_hi"],low,high)
    t["plus2"]=int(t["direction"]=="slower" and t["delta_lo"]>2)
    return t


def effects(rows,tasks):
    cases=list(by(rows,(*ID,"phase","base","arm","run")).values())
    runs=[collect(tasks[g[0]["model"],g[0]["index"]],g) for g in cases]
    groups=by(runs,(*ID,"phase","base","arm"))
    summary=[reduce_runs(tasks[k,i],v) for (k,i,*_),v in sorted(groups.items())]
    return runs,summary


def quantities(group,arm,phase):
    label=group[0]
    if (label["pr"],label["mode"]) not in EDGE:
        return
    atoms={}
    for z in group:
        atoms[z["n"],z["request"],z["run"]]=z
    assert len(atoms)==len(group)
    for first,second in EDGE.get((label["pr"],label["mode"]),()):
        stats=[]
        for r in range(3):
            observations=[]
            records=[]
            for j in range(REPS):
                u,v=atoms[first,j,r],atoms[second,j,r]
                assert u["doc"]==v["doc"]
                records.extend([u,v])
                observations.append(v["delta"]-u["delta"])
            x=percentile(observations)
            stats.append(dict(change=x["ratio"],lo=x["lo"],hi=x["hi"],valid=min(t["valid"] for t in records),
                              same=sum(t>0 for t in observations),below=sum(t<0 for t in observations),
                              aa_hi=max(abs(median([s["aa"] for s in records if s["n"]==n])-1)
                                        for n in (first,second)),
                              stable=int(all((abs(median([s["aa"] for s in records if s["n"]==n])-1)<.01
                                              if phase=="full" else
                                              (1/1.05<=median([s["aa"] for s in records if s["n"]==n])<=1.05
                                               or abs(median([s["aa_delta"] for s in records if s["n"]==n]))<2))
                                              for n in (first,second)))))
        a,b,c=stats
        valid=min(z["valid"] for z in stats)
        stable=min(b["stable"],c["stable"])
        lo,hi=min(b["lo"],c["lo"]),max(b["hi"],c["hi"])
        direction=("invalid" if not valid else "unstable" if not stable else "increase" if lo>0 else
                   "decrease" if hi<0 else "unresolved")
        yield dict(model=label["model"],pr=label["pr"],phase=phase,arm=arm,base=label["base"],mode=label["mode"],
                   first=first,second=second,valid=valid,stable=stable,direction=direction,lo=lo,hi=hi,
                   delta=mean([b["change"],c["change"]]),delta0=a["change"],delta1=b["change"],delta2=c["change"],
                   positive=b["same"]+c["same"],negative=b["below"]+c["below"],aa=max(b["aa_hi"],c["aa_hi"]))


def edges(pairs):
    groups=by(pairs,("model","pr","phase","mode","base","arm"))
    for (_,_,ph,_,_,a),g in sorted(groups.items()):
        yield from quantities(g,a,ph)


def crosswalk(summary):
    chosen=[q for q in summary if q["base"]=="old" and q["arm"] in ("first","half","new","restore")]
    for _,group in sorted(by(chosen,ID).items()):
        outcomes={(z["phase"],z["arm"]):z for z in group}
        assert len(outcomes)==6
        t=outcomes["full","new"]
        local=outcomes["local","new"]
        v={j:t[j] for j in (*ID,"active","n","q","mode","prefix","layers")}
        for key,(ph,arm) in dict(site=("local","new"),fix=("local","restore"),first=("full","first"),
                                half=("full","half"),all=("full","new"),restore=("full","restore")).items():
            z=outcomes[ph,arm]
            v.update({key+"_"+s:z[s] for s in ("valid","stable","direction","delta","ratio")})
        if all(x["valid"] and x["stable"] for x in (t,local)):
            prediction=t["layers"]*local["delta"]
            v.update(projected_delta=prediction,predicted=1+prediction/t["old_us"],
                     error_pp=(prediction-t["delta"])/t["old_us"]*100)
        yield v


def main(root=RESULTS,dest=ROOT):
    graph,tests,ids,pairs=[],[],[],[]
    for k in MODELS:
        for r in range(3):
            batch=parse(root/"backend"/f"{k}-{r}.jsonl.gz",k,r)
            for output,items in zip((graph,tests,ids,pairs),batch,strict=True):
                output.extend(items)
    tasks=audit(graph,tests,ids,pairs)
    runs,summary=effects(pairs,tasks)
    for key,table in (("launches",graph),("checks",tests),("requests",ids),("pairs",pairs),("runs",runs),
                      ("summary",summary),("steps",list(edges(pairs))),("scopes",list(crosswalk(summary)))):
        write_csv(dest/f"backend_{key}.csv",table)
        print(key,len(table))
    for k in LABELS:
        print(k,Counter((z["pr"],z["active"],z["direction"]) for z in summary
                        if z["base"]=="old" and z["arm"]=="new" and z["phase"]==k))


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("--smoke",type=Path)
    opts=p.parse_args()
    preflight(opts.smoke) if opts.smoke else main()
