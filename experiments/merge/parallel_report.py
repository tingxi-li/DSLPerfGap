"""Paired tests of partitioning a reduction or rearranging hits."""
from statistics import mean

from .build import RESULTS
from .graph_report import ROOT,by
from .parallel_design import PARTS,VARIANTS,PR,trace,workload,scale,screen
from .stats import data,pair,write_csv

PROPS=("phase","index","n","outer","inner","prep","base","arm","pieces")


def check_spec(record, spec):
    # Run.bench sets inner to repetitions only in time records.
    # Configuration, input, plan, layout and check records keep the tensor width.
    assert record["kind"] in ("plan","layout","input","check","time")
    expected = dict(spec, inner=1) if record["kind"]=="time" else spec
    assert all(record[k]==v for k,v in expected.items()), (record["kind"],expected)


def extract_runs(records,r,smoke=False):
    h=records[1]
    assert h["pr"]==PR and h["run"]==r and h["smoke"]==smoke
    assert len(h["hashes"])==4
    groups=by([x for x in records if x["kind"] in ("check","time")],("phase","index"))
    plans={x["index"]:x for x in records if x["kind"]=="plan"}
    layouts={(x["index"],x["pattern"]):x for x in records if x["kind"]=="layout"}
    design={("factor",x["index"]):x for x in screen()}
    design.update({("placement",i):x for i,x in enumerate(scale())})
    if not smoke:
        assert set(groups)==set(design)
    for (phase,j),block in sorted(groups.items()):
        d=design[phase,j]
        for x in block:
            check_spec(x,d)
        n,o,w=d["n"],d["outer"],d["inner"]
        label=dict(run=r,index=j,n=n,outer=o,inner=w,phase=phase)
        checked=[x for x in block if x["kind"]=="check"]
        results=[x for x in block if x["kind"]=="time"]
        factors=phase=="factor"
        if factors:
            plan=plans[j]
            check_spec(plan,d)
            assert plan["launches"]==[trace(o,n,w,p) for p in (1,*PARTS[j])]
            xs=sorted((z for z in records if z["kind"]=="input" and z["index"]==j),
                      key=lambda t:t["block"])
            assert len(xs)==len(results)==(3 if smoke else 31)
            for x in xs:
                check_spec(x,d)
            assert all(s["seed_case"]==1_500_000_000+r*100_000_000+5000*PR+100*j+v
                       for v,s in enumerate(xs))
            assert all(x["block"]==v and len(x["order"])==1 for v,x in enumerate(results))
            assert all(x["prep"]=="evict" for x in results)
            names=["old","new","aa"]+["split"+str(k) for k in PARTS[j]]
            pairs=[("new","aa"),("old","new")]+[(a,b) for a in ("old","new") for b in names[3:]]
            aa=[("new","aa")]
            params=dict(mean_hits=mean(x["hits"] for x in xs),mean_unresolved=mean(x["unresolved"] for x in xs))
        else:
            for pat in ("packed","dispersed"):
                actual=layouts[j,pat]
                check_spec(actual,d)
                assert all(actual[k]==v for k,v in workload(n,o,pat).items())
            assert len(results)==2 and {x["prep"] for x in results}=={"repeat","evict"}
            names=[a+"_"+b for a in ("packed","dispersed") for b in VARIANTS]
            pairs=[("dispersed_"+k,"packed_"+k) for k in VARIANTS]
            aa=[(a+"_new",a+"_aa") for a in ("packed","dispersed")]
            pairs+=aa
            for p in ("packed_","dispersed_"):
                pairs.extend((p+a,p+b) for a,b in (("old","new"),("new","split8"),
                 ("old","split8"),("new","nobreak"),("nobreak","unmasked")))
            params=dict(packed_steps=workload(n,o,"packed")["steps"],
                        dispersed_steps=workload(n,o,"dispersed")["steps"])
        assert all(z["inner"]==1 and set(z["samples"])==set(names)
                   and all(sorted(t)==sorted(names) for t in z["order"]) for z in results)
        checks=by(checked,("arm",))
        assert set(checks)=={(v,) for v in names}
        for cells in checks.values():
            assert len(cells)==(min(len(results),10) if factors else 1)
            if factors:
                assert [x["block"] for x in cells]==list(range(len(cells)))
        valid={k:all(a["passed"] for a in cells) for (k,),cells in checks.items()}
        for (mode,),times in sorted(by(results,("prep",)).items()):
            samples={k:[d for x in times for d in x["samples"][k]] for k in names}
            assert all(len(s)==(3 if factors and smoke else 31) for s in samples.values())
            stats={(a,b):pair(samples[a],samples[b]) for a,b in pairs}
            assert len(stats)==len(pairs)
            control=[stats[k] for k in aa]
            aa_ok=int(all(1/1.05<=x["ratio"]<=1.05 or abs(x["delta"])<2 for x in control))
            for (a,b),effect in stats.items():
                split=b.split("_")[-1]
                p=int(split[5:]) if split.startswith("split") else 1
                yield dict(**label,base=a,arm=b,prep=mode,pieces=p,valid=int(valid[a] and valid[b]),
                           all_valid=int(all(valid.values())),aa=aa_ok,**params,**effect)


def report(rows):
    for keys,vals in by(rows,PROPS).items():
        r=dict(zip(PROPS,keys))
        a,b,c=sorted(vals,key=lambda z:z["run"])
        assert (a["run"],b["run"],c["run"])==(0,1,2)
        if r["phase"]=="factor":
            r.update(trace(r["outer"],r["n"],r["inner"],r["pieces"]))
        else:
            r.update(packed_steps=a["packed_steps"],dispersed_steps=a["dispersed_steps"])
        r.update(valid=int(b["valid"] and c["valid"]),stable=min(b["aa"],c["aa"]),
                 all_valid=min(b["all_valid"],c["all_valid"]),
                 lower=min(b["lo"],c["lo"]),upper=max(b["hi"],c["hi"]))
        for t,y in enumerate((a,b,c)):
            for metric in ("ratio","delta","lo","hi","old_us","new_us"):
                r[metric+str(t)]=y[metric]
        for metric in ("ratio","delta","old_us","new_us"):
            r[metric]=(b[metric]+c[metric])/2
        r.update(harm=int(r["valid"] and r["lower"]>1.2),gain=int(r["valid"] and r["upper"]<1/1.10))
        yield r


def main(root=RESULTS,dest=ROOT):
    rows=[x for r in range(3) for x in extract_runs(data(root/"parallel"/f"grid-{r}.jsonl.gz"),r)]
    summary=list(report(rows))
    assert len(summary)==2*len(PARTS)+2*sum(map(len,PARTS.values()))+len(list(scale()))*18*2
    write_csv(dest/"parallel_runs.csv",rows)
    write_csv(dest/"parallel_summary.csv",summary)
    print("ANY",len(summary),"comparisons,",sum(not r["valid"] for r in rows),"invalid by run")


if __name__=="__main__":
    main()
