"""K3b. Transfer of isolated costs to full inference and SDPA bypass controls."""
from argparse import ArgumentParser
from pathlib import Path
from statistics import median

from .build import RESULTS
from .graph_report import ROOT,by
from .score_path_assets import MODELS
from .score_path_check import builds,parse
from .score_path_design import FULL,LOCAL,TEXT,PHASES,compare,grid
from .stats import write_csv

SHAPE=("model","index","dtype","mode","n","q","prefix","rows","heads","kv","width","layers")
ENDPOINT=(*SHAPE,"phase","base","arm","pr")


def preflight(folder,keys=MODELS):
    libs=builds(RESULTS)
    for k in keys:
        plans,checks,records=[],[],[]
        assert not list(parse(folder/f"{k}-0.jsonl.gz",k,0,libs,plans,checks,records,True))
        print(k,len(records),"settings",len(checks),"checks",sum(not v["valid"] for v in checks),"out",
              sum(v["arm"]=="default" and v["bypass"] for v in plans),"bypass",
              round(max(v["allocated"] for v in plans)/2**30,2),"GiB allocated",flush=True)


def verify_all(records,plans):
    for rows in by(records,("model","doc","n")).values():
        assert len({x["token_hash"] for x in rows})==1
    for rows in by(records,("model",)).values():
        assert len({x["model_sha"] for x in rows})==len({x["eager"] for x in rows})==1
    assert len({v["doc"] for v in records})==9
    for rows in by(records,("run","request")).values():
        assert len({v["doc"] for v in rows})==1
    for rows in by(plans,("model","index","phase","arm")).values():
        assert sorted(v["run"] for v in rows)==[0,1,2]
        assert len({(v["nodes"],v["geometry"],v["explicit"],v["sdpa"]) for v in rows})==1


def aggregate(rows):
    assert len(rows)==len({v["doc"] for v in rows})==9
    assert {(v["run"],v["request"]) for v in rows}=={(i,j) for i in range(3) for j in range(3)}
    return rows[0]


def estimate(rows):
    aggregate(rows)
    out=dict(valid=sum(q["valid"] for q in rows),strict=sum(q["strict"] for q in rows),
             argmax=sum(q["argmax"] for q in rows),nreq=len(rows))
    out["eligible"]=int(out["valid"]==len(rows))
    for f in ("ratio","delta","old_us","new_us","aa","aa_delta"):
        x=sorted(q[f] for q in rows)
        out[f]=x[4]
        out[f+"_lo"]=x[1]
        out[f+"_hi"]=x[-2]
    parts=[median(q["ratio"] for q in rows if q["run"]==r) for r in range(3)]
    out.update(process_min=min(parts),process_max=max(parts),
               aa_abs=median(abs(q["aa"]-1) for q in rows),aa_worst=max(abs(q["aa"]-1) for q in rows))
    lo=min(out["ratio_lo"],min(parts))
    hi=max(out["ratio_hi"],max(parts))
    for t in (1,2,5,10,20):
        out["slow"+str(t)]=int(out["eligible"] and lo>1+t/100)
        out["fast"+str(t)]=int(out["eligible"] and hi<1/(1+t/100))
        out["near"+str(t)]=int(out["eligible"] and 1/(1+t/100)<=lo and hi<=1+t/100)
    return out


def results(runs):
    for key,rows in sorted(by(runs,ENDPOINT).items()):
        yield dict(**dict(zip(ENDPOINT,key,strict=True)),**estimate(rows))


def forecast(runs):
    cases=by(runs,("model","index","run","request"))
    for group in cases.values():
        table={(v["phase"],v["base"],v["arm"]):v for v in group}
        assert len(table)==len(group)==sum(len(list(compare(t))) for t in PHASES)
        for h,p in TEXT.items():
            base=h+"_old"
            for v in ("first","half","new","restore"):
                name=h+"_"+v
                full=table["full",base,name]
                n=1 if v=="first" else full["layers"]//2 if v=="half" else full["layers"]
                arm=h+("_restore" if v=="restore" else "_new")
                o=table["operator",base,arm]
                u=table["kernel",base,arm]
                z={k:full[k] for k in (*SHAPE,"run","request","doc")}
                z.update(pr=p,scope=v,count=n,valid=int(u["valid"] and o["valid"] and full["valid"]),
                         full=full["delta"],baseline=full["old_us"],ratio=full["ratio"],
                         forecast=o["delta"]*n,kernel=u["delta"]*n,operator_us=o["delta"],
                         operator_ratio=o["ratio"],kernel_ratio=u["ratio"],
                         error=full["delta"]-n*o["delta"],raw_error=full["delta"]-n*u["delta"],
                         share=100*o["old_us"]*n/full["old_us"],observed_pct=100*full["delta"]/full["old_us"])
                z["predicted_pct"]=100*z["forecast"]/z["baseline"]
                z["error_pct"]=z["observed_pct"]-z["predicted_pct"]
                yield z


def offsets(pairs):
    names=(*SHAPE,"pr","scope","count")
    for key,rows in sorted(by(pairs,names).items()):
        aggregate(rows)
        out=dict(**dict(zip(names,key,strict=True)),eligible=int(all(v["valid"] for v in rows)))
        for f in ("full","baseline","ratio","forecast","kernel","operator_us","operator_ratio","kernel_ratio",
                  "error","raw_error","share","observed_pct","predicted_pct","error_pct"):
            out[f]=median(q[f] for q in rows)
        out.update(mae=median(abs(q["error_pct"]) for q in rows),
                   same_sign=sum(q["full"]*q["forecast"]>0 for q in rows))
        yield out


def exposure(cells,plans):
    for (k,i),rows in sorted(by(cells,("model","index")).items()):
        table={(v["phase"],v["base"],v["arm"]):v for v in rows}
        g=[t for t in plans if t["model"]==k and t["index"]==i and t["phase"]=="full"]
        default=[t for t in g if t["arm"]=="default"]
        assert len(default)==3
        for h,p in TEXT.items():
            a=h+"_old"
            b=h+"_new"
            w={ph:table[ph,a,b] for ph in PHASES}
            v=w["full"]
            meta={k:v[k] for k in SHAPE}
            out=dict(**meta,pr=p,eligible=int(all(t["eligible"] for t in w.values())),
                     same_other=int(all(t["same_other"] for t in g if t["arm"] in (a,b))),
                     default_bypass=int(all(t["bypass"] for t in default)),
                     default=table["full","default","default_new"]["ratio"],
                     default_us=table["full","default","default_new"]["old_us"],
                     stock=table["full","default","stock"]["ratio"],strict=v["strict"],argmax=v["argmax"])
            for ph,x in w.items():
                for field in ("ratio","delta","old_us","slow20","fast10","slow2","fast2","near2","aa_abs"):
                    out[ph+"_"+field]=x[field]
            for tag in ("first","half","restore"):
                x=table["full",a,h+"_"+tag]
                out.update({tag:x["ratio"],tag+"_delta":x["delta"],tag+"_eligible":x["eligible"]})
            yield out


def main(root=RESULTS,dest=ROOT):
    libs=builds(root)
    records,plans,checks,runs=[],[],[],[]
    for k in MODELS:
        for r in range(3):
            runs.extend(parse(root/"score_path"/f"{k}-{r}.jsonl.gz",k,r,libs,plans,checks,records))
    verify_all(records,plans)
    count=sum(len(grid(k)) for k in MODELS)
    assert len(records)==count*9==360
    assert len(checks)==3*len(plans)==len(records)*(len(FULL)+2*len(LOCAL))
    cells=list(results(runs))
    scenarios=list(exposure(cells,plans))
    paired=list(forecast(runs))
    for tag,t in dict(records=records,nodes=plans,checks=checks,runs=runs,cells=cells,
                      scenarios=scenarios,forecast=paired,errors=list(offsets(paired))).items():
        write_csv(dest/f"score_path_{tag}.csv",t)
    print("K3b",len(cells),"contrasts",sum(t["eligible"] for t in cells),"eligible")
    for p in TEXT.values():
        g=[x for x in scenarios if x["pr"]==p and x["eligible"]]
        print(p,len(g),"eligible model conditions",sum(x["kernel_slow20"] for x in g),
              "local losses",sum(x["full_slow2"] for x in g),"model losses",
              sum(x["default_bypass"] for x in g),"default bypasses")


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("--smoke",type=Path)
    p.add_argument("--only",nargs="+",choices=MODELS)
    args=p.parse_args()
    if args.smoke:
        preflight(args.smoke,args.only or MODELS)
    else:
        main()
