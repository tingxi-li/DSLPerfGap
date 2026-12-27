"""D4. Immediate transitions, cumulative effects and the matched public workload."""
from argparse import ArgumentParser
from collections import Counter
from itertools import product
from pathlib import Path
from statistics import median

from .build import HERE,RESULTS
from .decode_history_check import parse,history
from .decode_history_design import ALL,ARMS,HISTORY,PHASES,Published,geometry,INDEX
from .design import read
from .graph_report import ROOT,by
from .review_fix_report import classify
from .split_grid_report import steady
from .stats import pair,write_csv

PAIRS={"parent_copy":("parent","aa"),"fix_copy":("fix","zz"),
       "change":("parent","landed"),"next":("landed","inkling"),
       "orientation":("inkling","orientation"),"patch":("orientation","fix"),
       "net":("parent","fix"),"prior":("parent","orientation"),
       "since":("landed","fix")}
DUP={"parent":"aa","fix":"zz"}


def variants(key):
    return list(product(*[(a,DUP[a]) if a in DUP and not key.endswith("_copy") else (a,) for a in PAIRS[key]]))


def fields(c,sm,arm="fix"):
    info=geometry(c,sm,arm)
    return dict(case=c.key,mode=c.mode,batch=c.batch,length=c.length,mla=int(c.mla),
                cache=getattr(c,"cache","bf16"),forced=getattr(c,"forced",0),sm=sm,**info)


def contrasts(r,c,sm,x,valid):
    for ph in PHASES:
        for key in PAIRS:
            for j,(a,b) in enumerate(variants(key)):
                yield dict(**fields(c,sm),run=r,phase=ph,contrast=key,alternative=j,
                           old=a,new=b,valid=valid,**pair(x[ph,a],x[ph,b]))


def summarize(runs):
    for (case,ph),g in sorted(by(runs,("case","phase")).items()):
        controls=[t for t in g if t["run"] and t["contrast"].endswith("_copy")]
        assert len(controls)==4
        stable=all(steady(t) for t in controls)
        ok=all(t["valid"] for t in g)
        for (key,),z in sorted(by(g,("contrast",)).items()):
            assert len(z)==len(variants(key))*3
            a,b=PAIRS[key]
            main=sorted([v for v in z if v["alternative"]==0],key=lambda t:t["run"])
            assert [v["run"] for v in main]==[0,1,2]
            cfg=fields(INDEX[case],main[0]["sm"])
            out=classify(z)
            for k in ("ratio","old_us","new_us","delta"):
                out[k]=median(v[k] for v in main)
            for v in main:
                out["ratio"+str(v["run"])]=v["ratio"]
            for k in ("gain","loss","plus2","within5","safe20"):
                out[k]=int(out[k] and ok and stable)
            yield dict(**cfg,phase=ph,contrast=key,old=a,new=b,alternatives=len(z)//3,
                       valid=int(ok),stable=int(stable),**out)


def compilation(records):
    for (name,a),g in sorted(by(records,("case","arm")).items()):
        assert {v["run"] for v in g}=={0,1,2}
        for (i,),z in by(g,("layer",)).items():
            assert len(z)==3 and all(len({t[k] for t in z})==1 for k in
                  ("output","partial_output","partial_lse","reference","changed","changed_prior"))
        keys=[k for k in g[0] if k.startswith(("first_","second_"))]
        assert all(len({t[k] for t in g})==1 for k in keys)
        n=sum(v["run"]==0 for v in g)
        yield dict(**fields(INDEX[name],g[0]["sm"],a),arm=a,valid=min(t["valid"] for t in g),layers=n,
                   **{k:g[0][k] for k in keys},
                   old_exact=sum(not v["changed"] for v in g if v["run"]==0),
                   prior_exact=sum(not v["changed_prior"] for v in g if v["run"]==0),
                   old_same=sum(v["parent_partials"] for v in g if v["run"]==0),
                   landed_same=sum(v["landed_partials"] for v in g if v["run"]==0),
                   prior_same=sum(v["prior_partials"] for v in g if v["run"]==0),
                   max_l2=max(float(t["reference_l2"]) for t in g))


def reported():
    rows=read(HERE/"decode_history_public.csv")
    items={Published(int(t["batch"]),t["cache"],int(t["forced"])).key:t for t in rows}
    assert len(rows)==len(items)==14 and set(items)<=set(INDEX)
    for k,q in items.items():
        c=INDEX[k]
        assert "GB200"==q["reported_device"] and int(q["cap"])==c.cap(108)
        if c.forced:
            assert q["source"].endswith("/pull/56818") and q["prior"]==q["fix"]
            assert not q["parent"] and not q["landed"]
        else:
            assert q["source"].endswith("/issues/56817")
            assert all(float(q[a])>0 for a in ("parent","landed","prior","fix"))
    return items


def followup(loaded,recheck,d2):
    public=reported()
    initial={q["case"]:q for q in d2 if q["phase"]=="both" and q["contrast"]=="fixed"}
    assert len(initial)==31
    comp={(v["case"],v["arm"]):v for v in loaded}
    observations={(v["case"],v["phase"],v["contrast"]):v for v in recheck}
    for c in ALL:
        n=c.key
        p=public.get(n)
        source="history" if c.mode!="published" else "control" if c.forced else "issue" if p else "extra"
        for ph in PHASES:
            row=dict(case=n,phase=ph,mode=c.mode,source=source,batch=c.batch,length=c.length,mla=int(c.mla),
                     cache=getattr(c,"cache","bf16"),reported=p["source"] if p else None)
            ok=(n,"parent") in comp
            row.update(available=int(ok),d2_loss=initial[n]["loss"] if ph=="both" and n in initial else None)
            if ph=="stage1" and p:
                for k in ("parent","landed","prior","fix"):
                    row["public_"+k]=p[k]
            if ok:
                cells={k:observations[n,ph,k] for k in PAIRS}
                t=cells["change"]
                row.update(valid=t["valid"],stable=t["stable"],width=t["width"],live=t["live"],stride=t["stride"],
                           requested=t["requested"],cap=t["cap"],early=t["early"],
                           same_cubin_as_prior=int(comp[n,"orientation"]["first_cubin"]==comp[n,"fix"]["first_cubin"]),
                           recovered=int(t["loss"] and cells["net"]["safe20"]),
                           near=int(t["loss"] and cells["net"]["within5"]),
                           persistent=int(t["loss"] and cells["net"]["loss"]),
                           duplicate_alarm=int(any(cells[k]["gain"] or cells[k]["loss"]
                                                   for k in ("parent_copy","fix_copy"))))
                for k in ("change","next","orientation","prior","patch","since","net"):
                    for key in ("ratio","loss","gain","plus2","within5"):
                        row[k+"_"+key]=cells[k][key]
                row["parent"]=cells["change"]["old_us"]
                for k,contrast in (("landed","change"),("inkling","next"),("prior","prior"),("fix","net")):
                    row[k]=cells[contrast]["new_us"]
            yield row


def preflight(folder):
    probe,check,t,manifest=parse(folder,0,history(RESULTS/"review_fix"),True)
    assert not t
    print("D4 modes",[(x["cache"],x["usable"]) for x in probe if x["arm"]=="parent"])
    print("D4 settings",len(manifest),"checks",len(check),"passed",sum(x["valid"] for x in check))
    print("Differences",Counter(t["case"] for t in check if t["changed"]))
    assert all(t["valid"] for t in check)


def main(root=RESULTS,dest=ROOT):
    observed,checks,signals,maps=[],[],[],[]
    d2=history(root/"review_fix")
    for r in range(3):
        p,c,t,m=parse(root/"decode_history",r,d2)
        observed.extend(p)
        checks.extend(c)
        signals.extend(t)
        maps.append(m)
    assert maps[0]==maps[1]==maps[2] and len(signals)==3*len(maps[0])
    files=list(compilation(checks))
    runs=[v for q in signals for v in contrasts(*q)]
    summary=list(summarize(runs))
    outcomes=list(followup(files,summary,read(dest/"review_fix_cases.csv")))
    assert len(outcomes)==2*len(ALL)==94
    assert len(files)==len(maps[0])*len(ARMS)
    assert len(summary)==len(maps[0])*len(PHASES)*len(PAIRS)
    for name,data in (("probe",observed),("checks",checks),("code",files),
                      ("runs",runs),("summary",summary),("outcomes",outcomes)):
        write_csv(dest/f"decode_history_{name}.csv",data)
        print(name,len(data))
    for ph in PHASES:
        live=[t for t in outcomes if t["available"] and t["phase"]==ph]
        print(ph,Counter((t["source"],t["change_loss"],t["net_loss"]) for t in live))


if __name__=="__main__":
    cli=ArgumentParser()
    cli.add_argument("--smoke",type=Path)
    t=cli.parse_args()
    preflight(t.smoke) if t.smoke else main()
