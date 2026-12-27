"""Aggregate per-process measurements of assignment-by-token vs group-by-expert."""
from statistics import mean,geometric_mean

from .build import RESULTS
from .graph_report import by,ROOT
from .moe_design import DIMS,boundary,grid,public
from .stats import data,pair,write_csv


def first_bad(entry):
    return next((i+1 for i,v in enumerate(entry["finite"]) if not v),None)


def timer(records,smoke=False):
    assert bool(records[1]["smoke"])==smoke
    rows={}
    for x in records:
        if x["kind"]=="inplace_check":
            rows[x["key"],x["m"]]=x["traces"]
        if x["kind"]!="time":
            continue
        key=x["key"]
        count=x["m"]
        sample=x["samples"]
        assert x["phase"]=="developer" and x["inner"]==10
        assert len(x["order"])==len(x["exact"])==len(x["id_valid"])==100
        assert all(sorted(a)==["aa","new","old"] for a in x["order"])
        assert len(sample["old"])==len(sample["new"])==100
        observed=rows[key,count]
        yield dict(pr=x["pr"],run=x["run"],key=key,m=count,
                   valid=int(x["valid"]),same=sum(x["exact"]),gates=sum(x["id_valid"]),
                   l2=max(c["rel_l2"] for c in x["checks"].values()),
                   inplace_first_old=first_bad(observed["old"]),inplace_first_new=first_bad(observed["new"]),
                   mean_old=mean(sample["old"]),mean_new=mean(sample["new"]),
                   mean_ratio=mean(sample["new"])/mean(sample["old"]),
                   old=x["traces"]["old"][0]["assignment"],new=x["traces"]["new"][0]["assignment"],
                   aa=pair(sample["old"],sample["aa"])["ratio"],**pair(sample["old"],sample["new"]))
    if not smoke:
        assert set(rows)==set(public())


def probes(records,smoke=False):
    assert bool(records[1]["smoke"])==smoke
    keep=[x for x in records if x["kind"] in ("check","time","after")]
    groups=by(keep,("key","m","tied","p"))
    if not smoke:
        assert set(groups)==set(grid())
    for (key,m,tied,p),group in groups.items():
        check,=[x for x in group if x["kind"]=="check"]
        after,=[x for x in group if x["kind"]=="after"]
        log=check["traces"]
        limit=boundary(key)
        assert len(group)==4
        values=[x for x in group if x["kind"]=="time"]
        assert sorted(x["prep"] for x in values)==["evict","repeat"]
        info=dict(run=check["run"],pr=check["pr"],key=key,m=m,tied=tied,p=p,
                  cutoff=limit,active=check["active"],routes=m*DIMS[key][1],
                  selected=log["new"][0]["assignment"],
                  valid=int(check["valid"] and after["valid"]),exact=int(all(check["exact"].values())),
                  l2=max(t["rel_l2"] for t in check["checks"].values()),
                  **{a+"_nodes":kinds.count(0) for a,kinds in check["kinds"].items()},
                  **{a+"_blocks":r[0]["padded"]//r[0]["m_tile"] for a,r in log.items()})
        for x in values:
            s=x["samples"]
            assert set(s)=={"aa","old","new","direct","grouped"}
            assert all(sorted(a)==sorted(s) for a in x["order"]) and len(x["order"])==31
            aa=pair(s["old"],s["aa"])["ratio"]
            for a,b in (("old","new"),("grouped","direct"),("old","grouped"),
                        ("new",log["new"][0]["assignment"])):
                yield dict(**info,prep=x["prep"],base=a,arm=b,aa=aa,**pair(s[a],s[b]))


def combine(items,fields):
    for names,group in by(items,fields).items():
        a,b,c=group
        assert [x["run"] for x in group]==[0,1,2]
        valid=all(x["valid"] for x in group)
        row=dict(zip(fields,names))
        lo,hi=min(b["lo"],c["lo"]),max(b["hi"],c["hi"])
        row.update(valid=int(valid),low=lo,high=hi,aa=max(abs(b["aa"]-1),abs(c["aa"]-1)),
                   l2=max(x["l2"] for x in group),gain=int(valid and hi<=1/1.1),
                   harm=int(valid and lo>1.2),harm2=int(valid and lo>1.2 and min(b["delta_lo"],c["delta_lo"])>2),
                   ratio0=a["ratio"],ratio1=b["ratio"],ratio2=c["ratio"],
                   ratio=geometric_mean([b["ratio"],c["ratio"]]))
        for k in ("old_us","new_us","delta","direct_blocks","grouped_blocks","active","mean_ratio"):
            if k in a:
                row[k]=mean((b[k],c[k]))
        if "inplace_first_new" in a:
            row["nonfinite"]=sum(x["inplace_first_"+n] is not None for n in ("old","new") for x in group)
        if "direct_nodes" in a:
            for k in ("direct_nodes","grouped_nodes","old_nodes","new_nodes","cutoff","routes","selected"):
                assert len({x[k] for x in group})==1
                row[k]=a[k]
        yield row


def contrasts(cells):
    for keys,group in by(cells,("pr","key","m","tied","prep","base","arm")).items():
        common=dict(zip(("pr","key","m","tied","prep","base","arm"),keys))
        if common["m"]==1:
            continue
        v={x["p"]:x for x in group}
        a,b=v[1],v[common["m"]]
        yield dict(**common,valid=int(a["valid"] and b["valid"]),
                   concentrated=a["ratio"],dispersed=b["ratio"],iid=v.get(0,{}).get("ratio"),
                   concentrated_harm=a["harm"],dispersed_gain=b["gain"],
                   active_a=a["active"],active_b=b["active"],old_a=a["old_us"],old_b=b["old_us"],
                   new_a=a["new_us"],new_b=b["new_us"],blocks_a=a["grouped_blocks"],
                   blocks_b=b["grouped_blocks"],direct=a["direct_blocks"],
                   multiplier=a["ratio"]/b["ratio"],aa=max(a["aa"],b["aa"]))


def report(root=RESULTS,dest=ROOT):
    special=[]
    cells=[]
    for r in range(3):
        special.extend(timer(data(root/"routing"/f"dev-{r}.jsonl.gz")))
        for pr in (29354,39016):
            cells.extend(probes(data(root/"routing"/f"{pr}-{r}.jsonl.gz")))
    timer_summary=list(combine(special,("pr","key","m","old","new")))
    summary=list(combine(cells,("pr","key","m","tied","p","prep","base","arm")))
    assert len(special)==75 and len(timer_summary)==25
    assert len(cells)==2*3*len(list(grid()))*2*4
    assert len(summary)==len(cells)//3
    gates=[]
    for (r,),subset in by(special,("run",)).items():
        assert len(subset)==25
        for key in ("all","anchor","m1","maverick","r1","coder","gptoss"):
            row=[x for x in subset if key=="all" or x["key"]==key
                 or (key=="m1" and x["m"]==1)
                 or (key=="anchor" and x["m"]==1 and x["key"]=="maverick")]
            for metric in ("ratio","mean_ratio"):
                gain=1/geometric_mean(x[metric] for x in row)
                worst=max(x[metric] for x in row)
                valid=all(x["valid"] for x in row)
                gates.append(dict(run=r,scope=key,mode=metric,n=len(row),valid=int(valid),gain=gain,
                                  worst=worst,admit=int(valid and gain>=1.1 and worst<=1.2)))
    for name,table in [("developer",special),("public",timer_summary),("gates",gates),("runs",cells),
                       ("cases",summary),("contrasts",list(contrasts(summary)))]:
        write_csv(dest/f"routing_{name}.csv",table)
    return gates


if __name__=="__main__":
    for x in report():
        if x["scope"] in ("all","anchor"):
            print(x)
