"""Wall, queued and graph contrasts of the host check and the device change."""
from statistics import median

from .build import RESULTS
from .graph_report import by,cluster,ROOT
from .iteration_design import ARMS,COUNTS,LENGTHS,MODELS,PAIR
from .stats import pair,data,write_csv

K=("model","length","phase","series")
ARMS0={"old","new","aa"}


def process(entry,valid,legacy=False):
    out={k:entry[k] for k in ("model","length","phase","request","run")}
    out.update(series="graph" if legacy else entry["series"],valid=int(valid))
    n=11 if entry["phase"]=="full" else 31
    labels=ARMS0|{"stock"} if legacy else set(ARMS)
    samples=entry["samples"]
    assert set(samples)==labels
    assert len(entry["order"])==n and all(set(g)==labels and len(g)==len(labels) for g in entry["order"])
    assert all(len(v)==n for v in samples.values())
    for key,(a,b) in PAIR.items():
        if {a,b}<=labels:
            result=pair(samples[a],samples[b])
            yield dict(**out,comparison=key,**result)


def extract(model,r,root):
    rows=data(root/"iteration"/f"{model}-{r}.jsonl.gz")
    head=rows[1]
    assert head["probe"]==["iter"] and head["iterator"].lstrip(" ")=="return iter(self.unbind(0))"
    assert not head["smoke"] and head["model"]==model and head["run"]==r
    if model=="grid":
        unbind={x["length"]:x["observed"] for x in rows if x["kind"]=="unbind"}
        assert unbind=={n:n for n in COUNTS}
        g={x["length"]:x["us"] for x in rows if x["kind"]=="generator"}
        assert set(g)==set(COUNTS) and all(len(t)==31 for t in g.values())
    else:
        config,=[x for x in rows if x["kind"]=="model_meta"]
        prev=data(root/"lookup"/f"1046-{model}-{r}.jsonl.gz")
        assert all(prev[1][k]==head[k] for k in ("pr","run","model","git","hashes","smoke"))
        assert all(prev[1][k]==config[k] for k in ("meta","documents","text"))
        earlier=[x for x in prev if x.get("length") in LENGTHS and x.get("pattern","real")=="real"]
        keep={}
        for x in earlier:
            if x["kind"]=="check":
                keep.setdefault((x["length"],x["phase"],x["request"]),{})[x["arm"]]=x["passed"]
        assert len(keep)==24 and all(set(d)==ARMS0|{"stock"} for d in keep.values())
        for x in earlier:
            if x["kind"]=="time" and (x["phase"]=="full" or x["prep"]=="evict"):
                yield from process(x,all(keep[x["length"],x["phase"],x["request"]].values()),True)
    def key(x):
        return x["length"],x["phase"],x["series"],x["request"]
    checks={key(x):x for x in rows if x["kind"]=="check"}
    for x in rows:
        if x["kind"]!="time":
            continue
        c=checks.pop(key(x))
        assert set(c["success"])==set(ARMS) and c["valid"]==all(c["success"].values())
        for z in process(x,c["valid"]):
            if model=="grid":
                z["guard_us"]=median(g[x["length"]])
                z["unbind"]=unbind[x["length"]]
            yield z
    assert not checks


def per_run(vals):
    for key,group in by(vals,(*K,"run","comparison")).items():
        z=dict(zip((*K,"run","comparison"),key))
        z.update(valid=min(x["valid"] for x in group))
        if z["model"]=="grid":
            x,=group
            z.update({k:v for k,v in x.items() if k!="request"})
        else:
            assert sorted(x["request"] for x in group)==list(range(6))
            for base in ("old_us","new_us"):
                z[base]=median(x[base] for x in group)
            for field,pref in (("ratio",""),("delta","delta_")):
                est,lo,hi=cluster([x[field] for x in group])
                z[field]=est
                z[pref+"lo"],z[pref+"hi"]=lo,hi
        yield z


def calibrate(q):
    if q["phase"]=="full":
        return abs(q["ratio"]-1)<.01
    return 1/1.05<=q["ratio"]<=1.05 or abs(q["delta"])<2


def summarize(runs):
    for key,items in by(runs,K).items():
        cases={a:sorted(group,key=lambda x:x["run"]) for (a,),group in by(items,("comparison",)).items()}
        assert all([x["run"] for x in t]==[0,1,2] for t in cases.values())
        ok=all(x["valid"] for x in items)
        stable=all(calibrate(x) for x in cases["aa"][1:])
        for name,(screen,u,v) in cases.items():
            z=dict(zip(K,key))
            both=([u,v]+cases["alternate"][1:]) if name=="new" else [u,v]
            low=min(t["lo"] for t in both)
            high=max(t["hi"] for t in both)
            z.update(comparison=name,valid=int(ok),stable=int(stable),ratio0=screen["ratio"],
                     ratio1=u["ratio"],ratio2=v["ratio"],lower=low,upper=high)
            for k in ("ratio","delta","old_us","new_us"):
                z[k]=(u[k]+v[k])/2
            if z["model"]=="grid":
                z.update(guard_us=(u["guard_us"]+v["guard_us"])/2,unbind=u["unbind"])
            z.update(shift=("invalid" if not ok else "unstable" if not stable else
                            "faster" if high<.99 else "slower" if low>1.01 else
                            "inside" if low>=.99 and high<=1.01 else "unresolved"),
                     gain10=int(ok and high<1/1.1),loss20=int(ok and low>1.2))
            yield z


def report(root=RESULTS,dest=ROOT):
    cases=[z for r in range(3) for model in MODELS for z in extract(model,r,root)]
    runs=list(per_run(cases))
    groups=list(summarize(runs))
    assert len(groups)==len(COUNTS)*3*len(PAIR)+2*len(LENGTHS)*2*(len(PAIR)+3)
    write_csv(dest/"iteration_cases.csv",cases)
    write_csv(dest/"iteration_runs.csv",runs)
    write_csv(dest/"iteration_summary.csv",groups)
    print(len(cases),"paired contrasts",len(groups),"summaries",sum(not x["valid"] for x in groups),"invalid")


if __name__=="__main__":
    report()
