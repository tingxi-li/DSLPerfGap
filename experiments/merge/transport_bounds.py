"""Order statistic sensitivity for matched effects and their ratio of ratios."""
from statistics import median

from .build import RESULTS
from .design import read
from .graph_report import ROOT,by
from .stats import data,lower_rank,write_csv
from .transport_design import TASK

COUNT=71*3*3*2
RANK=lower_rank(31,COUNT)


def bounds(samples):
    assert RANK==5
    assert all(len(x)==31 and min(x)>0 for x in samples.values())
    values={}
    for key,left,right in (("task","old","new"),("git","prior","merged")):
        values[key]=[b/a for a,b in zip(samples[left],samples[right],strict=True)]
    values["transfer"]=[b/a for a,b in zip(values["task"],values["git"],strict=True)]
    out={}
    for k,raw in values.items():
        z=sorted(raw)
        out.update({k+"_low":z[RANK-1],k+"_high":z[-RANK],k+"_mid":median(z)})
        if k in ("task","git"):
            out[k+"_votes"]=sum(y>1.2 for y in raw)
    return out


def fold(rows):
    a,b,c=sorted(rows,key=lambda r:r["run"])
    assert (a["run"],b["run"],c["run"])==(0,1,2)
    out={k:a[k] for k in ("id","pr","index","name","dev","signal","both_loss")}
    for k in ("task","git","transfer"):
        lo=min(x[k+"_low"] for x in (b,c))
        hi=max(x[k+"_high"] for x in (b,c))
        out[k+"_lo"]=lo
        out[k+"_hi"]=hi
        if k=="transfer":
            out["close"]=int(lo>1/1.05 and hi<1.05)
            out["away"]=int(hi<1/1.05 or lo>1.05)
            continue
        out[k+"_pass"]=int(a[k+"_high"]<1/1.10)
        out[k+"_loss"]=int(lo>1.20)
        out[k+"_least"]=min(b[k+"_votes"],c[k+"_votes"])
        out[k+"_gain"]=int(hi<1/1.10)
    out["replicated"]=out["signal"]*out["task_loss"]*out["git_loss"]
    return out


def main(root=RESULTS,dest=ROOT):
    cases={(int(x["id"]),int(x["index"])):x for x in read(dest/"transport_cases.csv")}
    rows=[]
    for i,pr in TASK.items():
        for r in range(3):
            for x in data(root/"transport"/f"{i}-{r}.jsonl.gz"):
                if x["kind"]!="time":
                    continue
                ix=x["index"]
                y=cases[i,ix]
                assert y["valid"]==y["stable"]=="1" and y["pr"]==str(pr)
                z=bounds(x["samples"])
                assert all(z[k+"_mid"]==float(y[k+str(r)]) for k in ("task","git","transfer"))
                rows.append(dict(id=i,pr=pr,run=r,index=ix,name=y["name"],dev=int(y["dev"]),
                            signal=int(y["signal"]),both_loss=int(y["both_loss"]),rank=RANK,tails=COUNT,**z))
    assert len(rows)==213 and len(cases)==71
    cells=[fold(v) for v in by(rows,("id","index")).values()]
    assert len(cells)==71
    write_csv(dest/"transport_bound_runs.csv",rows)
    write_csv(dest/"transport_bounds.csv",cells)


if __name__=="__main__":
    main()
