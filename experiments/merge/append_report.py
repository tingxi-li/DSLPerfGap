"""Quantify the API, graph, and shared metadata comparisons for paged writes."""
from statistics import geometric_mean,mean

from .append_design import generate,stack
from .build import HERE,RESULTS
from .design import read
from .graph_report import by
from .stats import data,pair,write_csv


def trials(log,which,r):
    pr=588 if which=="stack" else int(which)
    assert log[1]["which"]==which and log[1]["run"]==r and not log[1]["smoke"]
    cases=list(stack() if which=="stack" else generate(pr))
    assert sum(t["kind"]=="check" for t in log)==len(cases)
    for case in cases:
        rows=[x for x in log if x.get("index")==case["index"]]
        check,=[x for x in rows if x["kind"]=="check"]
        after,=[x for x in rows if x["kind"]=="after"]
        assert check["params"]==case
        names={"old","ready"} if pr==3524 else {"old","ready","known","shared"}
        if which=="stack":
            names.add("per_layer")
        assert set(check["kinds"])==names
        ok=check["valid"] and after["valid"]
        info={k:v for k,v in case.items() if k!="append"}
        info.update(valid=int(ok),run=r,elements=check["checked_elements"],
                    payload=check["payload_bytes"],which=which)
        modes={}
        if which!="stack":
            assert set(check["api"])==names
            modes["api"]=check["api"]
        times=[x for x in rows if x["kind"]=="time"]
        for x in times:
            mode=x["prep"] if x["phase"]=="graph" else "direct"
            assert mode not in modes and x["valid"]==check["valid"]
            assert len(x["order"])==31 and all(sorted(z)==sorted(names|{"aa"}) for z in x["order"])
            modes[mode]=x["samples"]
        assert set(modes)==({"evict","repeat"} if which=="stack" else {"evict","repeat","direct","api"})
        for arm in sorted(names-{"old"}):
            for mode,s in modes.items():
                if mode=="api":
                    result=dict(old_us=s["old"],new_us=s[arm],delta=s[arm]-s["old"],ratio=s[arm]/s["old"],
                                cost_us=s[arm]-s["ready"])
                else:
                    result=pair(s["old"],s[arm])
                    result.update(aa=pair(s["old"],s["aa"])["ratio"],
                                  cost_us=pair(s["ready"],s[arm])["delta"])
                yield dict(**info,mode=mode,arm=arm,old_nodes=check["kinds"]["old"].count(0),
                           new_nodes=check["kinds"][arm].count(0),**result)


def combine(cells):
    a,b,c=cells
    assert (a["run"],b["run"],c["run"])==(0,1,2)
    row={k:a[k] for k in ("which","pr","index","public","model","name","nnz","bs","page",
                           "prefix","heads","width","layers","depth","mode","arm","old_nodes",
                           "new_nodes","elements","payload")}
    assert all(x[k]==v for x in cells for k,v in row.items())
    valid=all(x["valid"] for x in cells)
    row.update(valid=int(valid),ratio0=a["ratio"],ratio1=b["ratio"],ratio2=c["ratio"],
               ratio=geometric_mean([b["ratio"],c["ratio"]]),
               **{k:mean([b[k],c[k]]) for k in ("old_us","new_us","cost_us","delta")})
    if a["mode"]!="api":
        lo=min(b["lo"],c["lo"])
        hi=max(b["hi"],c["hi"])
        row.update(lo=lo,hi=hi,harm=int(valid and lo>1.2),
                   harm2=int(valid and lo>1.2 and min(b["delta_lo"],c["delta_lo"])>2),
                   gain=int(valid and hi<=1/1.1),aa=max(abs(b["aa"]-1),abs(c["aa"]-1)))
    return row


def report(root=RESULTS,dest=RESULTS/"tables"):
    rows=[]
    for which in ("588","3524","stack"):
        for r in range(3):
            log=data(root/"append"/f"{which}-{r}.jsonl.gz")
            rows.extend(trials(log,which,r))
    cases=[combine(v) for v in by(rows,("which","index","mode","arm")).values()]
    public={(int(r["pr"]),int(r["index"])):r for r in read(HERE/"append_public.csv")}
    point={}
    for x in cases:
        if x["which"]=="stack":
            continue
        point[x["pr"],x["index"],x["mode"],x["arm"]]=x
        if x["public"]:
            rec=public[x["pr"],x["index"]]
            assert rec["name"]==x["name"] and int(rec["nnz"])==x["nnz"]
            x.update(reported=float(rec["after_us"])/float(rec["before_us"]))
    contrasts=[]
    for (which,mode,arm),group in by(cases,("which","mode","arm")).items():
        if which=="stack":
            for x in group:
                y=point[588,x["index"],mode,"ready"]
                x.update(old_scale=x["old_us"]/(y["old_us"]*x["layers"]),
                         new_scale=x["new_us"]/(y["new_us"]*x["layers"]),
                         single=y["ratio"],shared=point[588,x["index"],mode,"shared"]["ratio"])
            continue
        gate=[x for x in group if x["public"]]
        other=[x for x in group if not x["public"]]
        assert len(gate)==(16 if which=="588" else 3)
        row=dict(pr=which,mode=mode,arm=arm,n_gate=len(gate),n_other=len(other),
                 valid_gate=sum(x["valid"] for x in gate),valid_other=sum(x["valid"] for x in other))
        for i in range(3):
            rat=[x[f"ratio{i}"] for x in gate]
            row[f"gain{i}"]=1/geometric_mean(rat)
            row[f"worst{i}"]=max(rat)
            row[f"pass{i}"]=int(row["valid_gate"]==len(gate) and row[f"gain{i}"]>=1.1 and max(rat)<=1.2)
        if mode!="api":
            row.update(gate_harm=sum(x["harm"] for x in gate),other_harm=sum(x["harm"] for x in other),
                       other_harm2=sum(x["harm2"] for x in other),other_gain=sum(x["gain"] for x in other))
        contrasts.append(row)
    for k,v in [("runs",rows),("cases",cases),("gates",contrasts)]:
        write_csv(dest/f"append_{k}.csv",v)
    return contrasts


if __name__=="__main__":
    for item in report():
        print(item)
