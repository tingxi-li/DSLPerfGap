"""Keep within-origin and across-origin contrasts separate for the six A PRs."""
from collections import defaultdict
from statistics import median

import numpy as np

from .build import RESULTS
from .design import read
from .stats import data,interval,pair,write_csv
from .transport_design import ARMS,CHECKS,TASK,GRIDS,order,seed

ROOT=RESULTS/"tables"


def auxiliary_build(root=RESULTS):
    a,b=read(root/"transport_binary.csv")
    assert a["original"]=="1" and b["original"]=="0"
    fields=("inputs","sources","flags","old","new","sections","pr")
    assert all(a[k]==b[k] for k in fields)
    sections=read(root/"transport_sections.csv")
    assert len(sections)==2*int(a["sections"])>0
    def seq(d):
        return [(int(r["size"]),r["text"]) for r in sections if r["original"]==d]
    assert all(int(x["arch"])==80 for x in sections)
    assert seq("1")==seq("0")
    return dict(binary=a["binary"],before=a["old"],after=a["new"],sections=int(a["sections"]),
                same_binary=int(a["binary"]==b["binary"]),same_host=int(a["host"]==b["host"]),
                matched=len(seq("1")),size=sum(k for k,_ in seq("1")))


def tests(checks):
    assert len(checks)==len(CHECKS)
    out={}
    for c,(a,b) in CHECKS.items():
        rec,=[r for r in checks if r["comparison"]==c]
        rows=rec["tests"]
        assert len(rows)==10
        failures=sum(not x["passed"] for x in rows)
        assert rec["valid"]==(not failures)
        errors=[float(x["max_abs_error"]) for x in rows if x.get("max_abs_error") is not None]
        out.update({c+"_fail":failures,c+"_max":max(errors,default=None),
                    c+"_exact":int(not failures and len(errors)==10 and max(errors)==0)})
    return out


def moments(samples):
    assert set(samples)==set(ARMS)
    out={}
    for tag,(a,b) in CHECKS.items():
        p=pair(samples[a],samples[b])
        out.update({tag+"_"+k:x for k,x in p.items()})
    ratios={k:np.asarray(samples[b],float)/samples[a] for k,(a,b) in CHECKS.items()}
    change=ratios["git"]/ratios["task"]
    assert np.allclose(change,ratios["after"]/ratios["before"],rtol=1e-12,atol=1e-12)
    out["transfer"],out["transfer_lo"],out["transfer_hi"]=interval(change)
    out["stable"]=int(1/1.05<=out["aa_ratio"]<=1.05 or abs(out["aa_delta"])<2)
    return out


def review(i,r,aux,root=RESULTS):
    rows=data(root/"transport"/f"{i}-{r}.jsonl.gz")
    original=data(root/"cohort"/f"{i}-{r}.jsonl.gz")
    assert not rows[1]["smoke"] and rows[0]["seed"]==original[0]["seed"]==seed(i,r)
    for key in ("rev","harness","upstream","schedule"):
        assert rows[1][key]==original[1][key],(key,i,r)
    assert rows[1]["schedule"]==[int(x["index"]) for x in order(i,r)]
    meta,=[x for x in rows if x["kind"]=="loaded"]
    if i==8:
        assert aux["binary"]==meta["inputs"]["binary"]
        assert aux["before"]==meta["before"] and aux["after"]==meta["after"]
    assert not any(x["kind"]=="failed" for x in rows)
    assert sum(x["kind"]=="time" for x in rows)==GRIDS[i]
    for index in rows[1]["schedule"]:
        group=[x for x in rows if x.get("index")==index]
        assert all((x["run"],x["pr"],x["id"])==(r,TASK[i],i) for x in group)
        t,=[x for x in group if x["kind"]=="time"]
        cost,=[x for x in group if x["kind"]=="cost"]
        prev,=[x for x in original if x.get("index")==index and x["kind"]=="time"]
        assert prev["seed"]==t["seed"]==seed(i,r)+1000*index
        assert t["workload"]==prev["workload"]
        assert len(t["order"])==31 and all(sorted(p)==sorted(ARMS) for p in t["order"])
        assert all(len(s)==31 for s in t["samples"].values())
        yield dict(id=i,pr=TASK[i],run=r,index=index,name=t["workload"],seed=t["seed"],
                   old=meta["before"],new=meta["after"],elapsed=cost["elapsed_s"],
                   **tests([x for x in group if x["kind"]=="check"]),**moments(t["samples"]))


def summarize(original,trials):
    screen,u,v=sorted(trials,key=lambda t:t["run"])
    assert (screen["run"],u["run"],v["run"])==(0,1,2)
    assert all(s["name"]==original["name"] for s in trials)
    out={k:screen[k] for k in ("id","pr","index","name","old","new")}
    dev=int(original["dev"])
    stable=int(u["stable"] and v["stable"])
    out.update(dev=dev,signal=int(original["harmed"])*(1-dev),stable=stable,
               primary0=float(original["ratio0"]),primary1=float(original["ratio1"]),
               primary2=float(original["ratio2"]),primary_lo=float(original["lower"]))
    for tag in CHECKS:
        out[tag+"_fail"]=sum(x[tag+"_fail"] for x in trials)
        out[tag+"_exact"]=min(x[tag+"_exact"] for x in trials)
        out[tag+"_valid"]=int(not out[tag+"_fail"])
    valid=all(out[tag+"_valid"] for tag in CHECKS)
    exact=out["before_exact"] and out["after_exact"]
    out.update(valid=int(valid),origins_equal=int(exact),all_equal=min(out[t+"_exact"] for t in CHECKS))
    for tag in (*CHECKS,"transfer"):
        prefix=tag+"_" if tag!="transfer" else ""
        key=prefix+"ratio" if tag!="transfer" else tag
        for x in trials:
            out[tag+str(x["run"])]=x[key]
        out[tag]=(u[key]+v[key])/2
        out[tag+"_lo"]=min(x[tag+"_lo"] for x in (u,v))
        out[tag+"_hi"]=max(x[tag+"_hi"] for x in (u,v))
        if tag!="transfer":
            for k in ("old_us","new_us","delta"):
                out[prefix+k]=(u[prefix+k]+v[prefix+k])/2
    for tag in ("task","git"):
        out[tag+"_admit"]=int(valid and dev and out[tag+"0"]<=1/1.1)
        out[tag+"_loss"]=int(valid and not dev and out[tag+"_lo"]>1.2)
        out[tag+"_gain"]=int(valid and out[tag+"_hi"]<1/1.1)
    out["both_loss"]=out["git_loss"]*out["task_loss"]
    out["origin"]=("excluded" if not valid else "development" if dev else
                   "both" if out["both_loss"] else "task" if out["task_loss"] else
                   "git" if out["git_loss"] else "neither")
    return out


def decision(cases):
    dev,=[x for x in cases if x["dev"]]
    selected=[x for x in cases if x["signal"]]
    assert selected
    regular=[x for x in cases if x["valid"]]
    out={k:dev[k] for k in ("id","pr","old","new")}
    out.update(n=len(cases),valid=len(regular),stable=sum(x["stable"] for x in regular),
               exact=sum(x["origins_equal"] for x in regular),same=sum(x["all_equal"] for x in regular),
               signals=len(selected),dev=dev["name"],primary=dev["primary0"],task=dev["task0"],git=dev["git0"])
    complete=bool(len(regular)==len(cases))
    for tag in ("task","git"):
        out[tag+"_admit"]=int(complete and dev[tag+"_admit"])
    for label,group in (("selected",selected),("other",[x for x in cases if not x["dev"] and not x["signal"]])):
        for key in ("valid","task_loss","git_loss","both_loss"):
            out[label+"_"+key]=sum(x[key] for x in group)
    for name,flag in (("primary",lambda x:True),("stable",lambda x:x["stable"]),
                      ("exact",lambda x:x["origins_equal"]),
                      ("joint",lambda x:x["stable"] and x["origins_equal"])):
        keep=[x for x in selected if x["valid"] and flag(x)]
        out[name+"_n"]=len(keep)
        out[name+"_overlap"]=sum(x["both_loss"] for x in keep)
        out[name+"_path"]=int(out["task_admit"] and out["git_admit"] and flag(dev)
                               and bool(out[name+"_overlap"]))
    out["new_path"]=int(out["git_admit"] and any(x["git_loss"] for x in regular))
    out["relative"]=median((x["transfer"] for x in regular)) if regular else None
    return out


def analyze(root=RESULTS,dest=ROOT):
    aux=auxiliary_build(root)
    assert len(list((root/"transport").glob("*.jsonl.gz")))==len(TASK)*3
    trials=[x for r in range(3) for i in TASK for x in review(i,r,aux,root)]
    by=defaultdict(list)
    for x in trials:
        by[x["id"],x["index"]].append(x)
    original=[x for x in read(dest/"pairs.csv") if x["study"]=="cohort" and int(x["id"]) in TASK]
    assert len(original)==sum(GRIDS.values())==len(by)==71
    summary=[summarize(row,by[int(row["id"]),int(row["index"])]) for row in original]
    assert sum(x["signal"] for x in summary)==11
    prs=[decision([x for x in summary if x["id"]==i]) for i in TASK]
    write_csv(dest/"transport_build.csv",[aux])
    write_csv(dest/"transport_runs.csv",trials)
    write_csv(dest/"transport_cases.csv",summary)
    write_csv(dest/"transport_prs.csv",prs)
    print("Git losses, both labels, both plus both screens",
          sum(x["selected_git_loss"] for x in prs),sum(x["selected_both_loss"] for x in prs),
          sum(x["primary_path"] for x in prs), "PRs")


if __name__=="__main__":
    analyze()
