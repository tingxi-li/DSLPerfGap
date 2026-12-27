"""Reconstruct conditional layout and algorithm contrasts within paired blocks."""
from math import isclose
from statistics import median,mean

from .build import RESULTS
from .graph_report import by,cluster,ROOT
from .stats import data,write_csv

COMMON={
    "total":("new","old"),
    "revert_v":("hybrid","old"),
    "v_new_k_new":("new","hybrid"),
}
MODEL={
    **COMMON,
    "control":("aa","old"),
    "k_old_v_old":("key","old"),
    "v_old_k_old":("value","old"),
    "k_old_v_new":("both","value"),
    "v_old_k_new":("both","key"),
    "code_old_v":("hybrid","key"),
    "code_new_v":("new","both"),
    "layout_interaction":("both","key","value","old"),
    "code_v_interaction":("new","hybrid","both","key")
}
DIMS=("model","length","chunk","layers","heads","kv_heads","d")
SETTING=(*DIMS,"phase","layer","effect")
MODELS=("tiny","q3","q25_3","smol17")


def verify_path(e):
    d=e["total"]
    for a,b,c in [("k_old_v_old","code_old_v","v_new_k_new"),
                  ("v_old_k_old","k_old_v_new","code_new_v"),
                  ("k_old_v_old","v_old_k_new","code_new_v")]:
        assert isclose(d,e[a]+e[b]+e[c],abs_tol=1e-8,rel_tol=1e-8)
    assert isclose(e["code_v_interaction"],e["code_new_v"]-e["code_old_v"],abs_tol=1e-8)
    assert isclose(e["layout_interaction"],e["k_old_v_new"]-e["k_old_v_old"],abs_tol=1e-8)


def block(times,full):
    """All estimates on raw paired differences in a single timing block."""
    out={}
    for name,arms in (MODEL if full else COMMON).items():
        val=times[arms[0]]-times[arms[1]]
        if len(arms)==4:
            val-=times[arms[2]]-times[arms[3]]
        out[name]=val
    if full:
        verify_path(out)
    return out


def extract(raw):
    groups=by([t for t in raw if t["kind"] in ("check","time","trace")],
              ("model","run","length","chunk"))
    assert len(groups)==6 and not raw[1]["smoke"]
    for (m,r,n,q),rows in groups.items():
        trace,=[x for x in rows if x["kind"]=="trace"]
        setting={k:trace[k] for k in DIMS}
        assert set(trace["plan"]["hybrid"])=={"hybrid"}
        queries=by([x for x in rows if x["kind"]!="trace"],("request","layer","phase"))
        assert len(queries)==42
        for (j,i,phase),v in queries.items():
            full=phase=="full"
            assert full==(i is None)
            if not full:
                assert i in (0,trace["layers"]//2,trace["layers"]-1)
            measures=MODEL if full else COMMON
            required=set(a for arms in measures.values() for a in arms)
            tested={z["arm"]:z for z in v if z["kind"]=="check"}
            assert required<=set(tested)
            x,=[z for z in v if z["kind"]=="time"]
            samples=x["samples"]
            assert len(x["order"])==(11 if full else 21) and all(sorted(a)==sorted(samples) for a in x["order"])
            assert all(len(s)==len(x["order"]) for s in samples.values())
            values=[block({k:s[t] for k,s in samples.items()},full) for t in range(len(x["order"]))]
            for name,arms in measures.items():
                ds=[w[name] for w in values]
                ok=all(tested[a]["passed"] for a in {*arms,"old"})
                denom=samples[arms[1]] if len(arms)==2 else samples["old"]
                yield dict(**setting,run=r,request=j,phase=phase,layer=i,effect=name,
                           valid=int(ok),delta=median(ds),average=mean(ds),old=median(samples["old"]),
                           rel=median(100*a/b for a,b in zip(ds,denom,strict=True)),
                           pp=median(100*a/b for a,b in zip(ds,samples["old"],strict=True)))


def summarize(items):
    for name,rows in by(items,(*SETTING,"run")).items():
        assert sorted(u["request"] for u in rows)==list(range(6))
        out=dict(zip((*SETTING,"run"),name))
        out.update(valid=min(x["valid"] for x in rows),average=mean(x["average"] for x in rows),
                   old=median(x["old"] for x in rows))
        for col in ("delta","rel","pp"):
            out[col],out[col+"_lo"],out[col+"_hi"]=cluster([u[col] for u in rows])
        yield out


def compose(folds):
    for key,rows in by(folds,(*DIMS,"run")).items():
        s=dict(zip((*DIMS,"run"),key))
        full={x["effect"]:x for x in rows if x["phase"]=="full"}
        assert set(full)==set(MODEL)
        avg={a:z["average"] for a,z in full.items()}
        verify_path(avg)
        ok=all(z["valid"] for z in full.values())
        aa=full["control"]["pp"]
        row=dict(**s,**avg,valid=int(ok),aa=aa,stable=int(abs(aa)<1))
        row["recovered"]=(avg["v_new_k_new"]/avg["total"] if
                          avg["total"]>0 and ok and abs(aa)<1 else None)
        for phase in ("op","update"):
            parts=[x for x in rows if x["phase"]==phase and x["effect"]=="v_new_k_new"]
            assert len(parts)==3
            row[phase+"_valid"]=min(t["valid"] for t in parts)
            row[phase+"_projected"]=median(t["delta"] for t in parts)*s["layers"]
            row[phase+"_residual"]=full["v_new_k_new"]["delta"]-row[phase+"_projected"]
        yield row


def confirm(folds):
    controls={tuple(x[k] for k in DIMS)+(x["run"],):x for x in folds if x["effect"]=="control"}
    for key,rows in by(folds,SETTING).items():
        s=dict(zip(SETTING,key))
        a,b,c=sorted(rows,key=lambda z:z["run"])
        assert (a["run"],b["run"],c["run"])==(0,1,2)
        aa=[controls[key[:len(DIMS)]+(j,)] for j in (1,2)]
        s.update(valid=min(b["valid"],c["valid"]),old=mean((b["old"],c["old"])),
                 stable_full=int(all(t["valid"] and abs(t["pp"])<1 for t in aa)))
        for j,x in enumerate((a,b,c)):
            for k in ("pp","delta","average","rel","pp_lo","pp_hi"):
                s[k+str(j)]=x[k]
        for k in ("pp","delta","average","rel"):
            s[k]=(b[k]+c[k])/2
        for k in ("pp","delta","rel"):
            s[k+"_lower"]=min(b[k+"_lo"],c[k+"_lo"])
            s[k+"_upper"]=max(b[k+"_hi"],c[k+"_hi"])
        s["material"]=(1 if s["pp_lower"]>1 else -1 if s["pp_upper"]< -1 else 0) if (
            s["phase"]=="full" and s["stable_full"] and s["valid"]) else None
        yield s


def joined(table,averages):
    chains=by(averages,DIMS)
    for key,rows in by(table,DIMS).items():
        full={x["effect"]:x for x in rows if x["phase"]=="full"}
        out=dict(zip(DIMS,key),valid=min(z["valid"] for z in full.values()),
                 aa_ok=full["control"]["stable_full"])
        for term,x in full.items():
            out[term]=x["pp"]
        for k in ("total","revert_v","v_new_k_new"):
            out[k+"_material"]=full[k]["material"]
        out["removed"]=int(out["total_material"]==1 and out["revert_v_material"] is not None
                           and full["revert_v"]["pp_upper"]<=1)
        for phase in ("op","update"):
            sites=[x for x in rows if x["phase"]==phase and x["effect"]=="v_new_k_new"]
            out[phase+"_positive"]=int(all(t["valid"] and t["delta_lower"]>0 for t in sites))
            out[phase+"_negative"]=int(all(t["valid"] and t["delta_upper"]<0 for t in sites))
        for q in sorted(chains[key],key=lambda d:d["run"]):
            if q["run"]:
                for k in ("recovered","op_residual","update_residual","op_projected","update_projected"):
                    out[k+str(q["run"])]=q[k]
        yield out


def main(root=RESULTS,dest=ROOT):
    raw=[u for name in MODELS for r in range(3)
         for u in extract(data(root/"kv_history"/f"{name}-{r}.jsonl.gz"))]
    folds=list(summarize(raw))
    averages=list(compose(folds))
    final=list(confirm(folds))
    summary=list(joined(final,averages))
    assert len(summary)==24 and len(averages)==72
    assert len(final)==24*(len(MODEL)+6*len(COMMON))
    for tag,items in (("requests",raw),("runs",folds),("means",averages),
                      ("effects",final),("summary",summary)):
        write_csv(dest/("layout_"+tag+".csv"),items)
    print("KV contrasts",len(summary),"model settings,",
          sum(z["removed"] for z in summary),"clear reversions of material regressions")


if __name__=="__main__":
    main()
