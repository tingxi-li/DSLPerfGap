"""K4c. Transfer the original site priorities onto two paired GroupNorm changes."""
from collections import defaultdict
import json
from math import prod
from statistics import mean

from .build import RESULTS
from .design import read
from .graph_report import ROOT,by
from .guard_design import MODELS,grid,sites
from .site_report import eval_setting
from .stats import data,write_csv

METRICS=("error_pp","signed_error_pp","calibrate_s","sign_correct","material_correct","local_false",
         "located","model_hit","model_false")


def guards(nodes):
    rank=sorted(range(len(nodes)),key=lambda i:-nodes[i]["count"]*nodes[i]["size"])
    chosen=[]
    for changed in (True,False):
        candidates=[i for i in rank if (nodes[i]["width"]<512)==changed]
        if candidates:
            chosen.append(candidates[0])
    return chosen+[i for i in rank if i not in chosen]


def collapse(q,rows):
    t=sites(q)
    result={}
    for v in sorted(rows,key=lambda z:int(z["site"])):
        i=int(v["site"])
        x=t[i]
        key=(x["shape"],v["stride"],x["groups"],x["eps"])
        n=result.setdefault(key,dict(index=len(result),slot=int(v["slot"]),count=0,width=x["span"],
                                     size=prod(json.loads(x["shape"])),first=i,config=x["name"]))
        n["count"]+=int(v["visits"])
        assert x["span"]==int(v["span"])
    assert sum(x["count"] for x in result.values())==len(t)
    return list(result.values())


def evaluate(q,phase,base,after,tab,slots,times):
    g=collapse(q,slots)
    coverage=guards(g)
    def lookup(i,ph):
        return tab[q["model"],q["index"],i,ph,base,after]
    full=lookup(-1,"full")
    decisions={"slower":1,"inside":0,"faster":-1}
    truth=dict(valid=int(full["valid"]),material=decisions.get(full["direction"]),
               old_us=float(full["old_us"]),delta=float(full["delta"]))
    ops={}
    for n in g:
        s=n["slot"]
        t=lookup(s,phase)
        ops[n["index"]]=dict(valid=int(t["valid"]),valid_screen=int(t["valid"]),delta0=float(t["delta0"]),
                       alarm=int(float(t["ratio0"])>1.20),harm20=int(t["harmed"]),
                       wall_s0=times[q["index"],s,phase],setup_s0=0)
    common=dict(**q,pr=46170 if base=="old" else 1112,regime="stress" if q["stress"] else "registered")
    for m in eval_setting(g,ops,truth,phase):
        m.pop("capture_s")
        yield dict(**common,**m)
    if base!="old":
        return
    alternate=[dict(g[i],index=j) for j,i in enumerate(coverage)]
    paired={j:ops[i] for j,i in enumerate(coverage)}
    for m in eval_setting(alternate,paired,truth,phase):
        if m["strategy"]=="first":
            m.update(strategy="guard",selection=json.dumps(coverage[:m["tested"]]))
            m.pop("capture_s")
            yield dict(**common,**m)


def summarize(records):
    key=("pr","regime","prep","budget","strategy")
    for vals,g in by(records,key).items():
        z=dict(zip(key,vals))
        z.update(n=len(g),eligible=sum(v["eligible"] for v in g),local_valid=sum(v["local_ok"] for v in g))
        for col in METRICS:
            values=defaultdict(list)
            criterion="local_ok" if col in ("located","local_false") else "eligible"
            for v in g:
                if v[criterion] and v[col] is not None:
                    values[v["model"]].append(float(v[col]))
            z[col+"_models"]=len(values)
            z[col+"_n"]=sum(map(len,values.values()))
            z[col]=mean(mean(a) for a in values.values()) if values else None
        yield z


def main(root=RESULTS,dest=ROOT):
    tab={(v["model"],int(v["index"]),int(v["slot"]),v["phase"],v["before"],v["after"]):v
         for v in read(dest/"guard_cells.csv")}
    slots=by([r for r in read(dest/"guard_slots.csv") if r["run"]=="0"],("model","index"))
    entries=[]
    for k in MODELS:
        raw=data(root/"guard"/f"{k}-0.jsonl.gz")
        times={(t["index"],t["slot"],t["phase"]):t["wall_s"] for t in raw
               if t["kind"]=="time" and t["phase"]!="full"}
        for q in grid(k):
            part=slots[k,str(q["index"])]
            for ph in ("evict","repeat"):
                for a,b in (("old","new"),("l_old","l_new")):
                    entries.extend(evaluate(q,ph,a,b,tab,part,times))
    assert len(entries)==20*2*4*(11+10)
    overview=list(summarize(entries))
    assert len(overview)==2*2*4*(11+10)
    write_csv(dest/"guard_policy.csv",entries)
    write_csv(dest/"guard_policy_summary.csv",overview)
    print("K4c",len(entries),"equal-count comparisons",len(overview),"summaries")


if __name__=="__main__":
    main()
