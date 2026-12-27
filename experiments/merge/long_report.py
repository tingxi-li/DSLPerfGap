"""Conditional effects for #16828, split-KV and causal tile restriction."""
from statistics import median

from .build import RESULTS,HERE
from .design import read
from .graph_report import cluster,by
from .long_design import HISTORY,TAGS,ARMS,GRID,MODELS,GEOMETRY,grid,verify,tiles,LENGTH
from .stats import data,pair,write_csv

PAIRS=(("old","aa"),("old","new"),("new","skip"),("old","skip"),
       ("old","tag090"),("old","before_split"),("old","split"),("old","causal"),
       ("before_split","split"),("split","causal"))
LOCAL=PAIRS
DIMS=("model","shape","heads","kv","d","length","chunk","base","arm")


def check_header(records,smoke):
    cfg=records[1]
    assert cfg["kind"]=="configuration" and cfg["smoke"]==smoke
    assert cfg["history"]==HISTORY and cfg["tags"]==TAGS
    assert sorted(cfg["sources"])==sorted(GRID[2:]) and len(set(cfg["sources"].values()))==len(GRID)-2
    if cfg["model"]!="grid":
        docs,=[x for x in records if x["kind"]=="cases"]
        key=cfg["model"]
        expected=[[r["doc"],r[key]] for r in read(HERE/"long_docs.csv") if int(r["run"])==cfg["run"]]
        assert docs["docs"]==expected
    return cfg


def parse(records,checks,traces,smoke=False):
    cfg=check_header(records,smoke)
    job=cfg["model"]
    local=job=="grid"
    col="index" if local else "request"
    items=[r for r in records if r["kind"] in ("check","dispatch","time")]
    grouped=by(items,(col,))
    expected=list(grid())
    if not smoke:
        assert sorted(i for (i,) in grouped)==list(range(64 if local else 6))
    for (j,),seq in sorted(grouped.items()):
        assert all(r["model"]==job and r["run"]==cfg["run"] for r in seq)
        if local:
            dims=expected[j]
            assert all(u[k]==v for u in seq for k,v in dims.items())
        else:
            h,kv,d=GEOMETRY[job]
            dims=dict(shape=job,heads=h,kv=kv,d=d,length=LENGTH,chunk=LENGTH)
        t,n=dims["length"],dims["chunk"]
        visits=tiles(t,n,dims["heads"],dims["kv"])
        key=dict(model=job,sample=j,run=cfg["run"],**dims,**visits)
        if local:
            raw=[x for x in seq if x["kind"]=="dispatch"]
            assert sorted(z["arm"] for z in raw)==sorted(GRID)
            for x in raw:
                assert x["estimate"]==visits
                names=[a["kernel"] for a in x["kernels"]]
                a=x["arm"]
                split=(n==1 and a in ("split","causal"))
                predicted=[] if a in ("old","aa") else (
                    ["kernel_unified_attention_3d","reduce_segments"] if split else ["kernel_unified_attention_2d"])
                assert names==predicted,(a,dims,names)
                for q,k in enumerate(x["kernels"]):
                    traces.append(dict(**key,arm=a,node=q,**k))
            early={r["arm"]:r["correct"]["finite"] and r["correct"]["rel_l2"]<=.002 for r in raw}
        arms=GRID if local else ARMS
        tested={r["arm"]:r for r in seq if r["kind"]=="check"}
        assert sorted(tested)==sorted(arms)
        valid={}
        for a,z in tested.items():
            v=bool(z["valid"] and (not local or early[a]))
            valid[a]=v
            checks.append(dict(**key,arm=a,peer=z["peer"],valid=int(v),top=z["top"],
                            exact=int(z["pair"]["exact"]),strict=int(z["pair"]["strict"]),
                            l2=z["anchor"]["rel_l2"],pair_l2=z["pair"]["rel_l2"]))
        x,=[r for r in seq if r["kind"]=="time"]
        count=21 if local else 7
        assert x["prep"]==("evict" if local else None) and x["inner"]==1 and len(x["order"])==count
        assert all(sorted(u)==sorted(arms) for u in x["order"])
        times=x["samples"]
        assert sorted(times)==sorted(arms) and all(len(u)==count for u in times.values())
        base=pair(times["old"],times["aa"])
        for a,b in LOCAL if local else PAIRS:
            ok=valid[a] and valid[b] and valid["old"] and valid["aa"]
            yield dict(**key,base=a,arm=b,valid=int(ok),aa=base["ratio"],aa_delta=base["delta"],
                       **pair(times[a],times[b]))


def reduce_cells(rows):
    for name,v in by(rows,(*DIMS,"run")).items():
        row=dict(zip((*DIMS,"run"),name))
        row.update(valid=min(a["valid"] for a in v))
        if name[0]=="grid":
            assert len(v)==1
            r=v[0]
            for k in ("old_us","new_us","delta","ratio","lo","hi","aa","aa_delta","fraction"):
                row[k]=r[k]
            row["stable"]=int(abs(row["aa_delta"])<2 or 1/1.05<=row["aa"]<=1.05)
        else:
            assert sorted(a["sample"] for a in v)==list(range(6))
            for k in ("old_us","new_us","aa","aa_delta","fraction"):
                row[k]=median(a[k] for a in v)
            row["stable"]=int(abs(row["aa"]-1)<.01)
            row["ratio"],row["lo"],row["hi"]=cluster([a["ratio"] for a in v])
            row["delta"]=median(a["delta"] for a in v)
        yield row


def summary(processes):
    for key,v in by(processes,DIMS).items():
        a,b,c=sorted(v,key=lambda d:d["run"])
        assert (a["run"],b["run"],c["run"])==(0,1,2)
        r=dict(zip(DIMS,key),valid=int(b["valid"] and c["valid"]),screen=a["valid"],
               stable=min(b["stable"],c["stable"]),aa=max(abs(b["aa"]-1),abs(c["aa"]-1)),
               lower=min(b["lo"],c["lo"]),upper=max(b["hi"],c["hi"]),fraction=b["fraction"])
        for i,o in enumerate((a,b,c)):
            for f in ("ratio","old_us","new_us","delta","lo","hi"):
                r[f+str(i)]=o[f]
        for f in ("ratio","delta","old_us","new_us"):
            r[f]=(b[f]+c[f])/2
        ok=r["valid"] and r["stable"]
        r["gain"]=int(ok and r["upper"]<1/1.10)
        r["harm"]=int(ok and r["lower"]>1.20)
        r["material"]=(1 if r["lower"]>1.01 else -1 if r["upper"]<.99 else 0) if ok else None
        yield r


def recover(table):
    for key,rows in by(table,DIMS[:-2]).items():
        cells={(x["base"],x["arm"]):x for x in rows}
        x=cells["old","new"]
        y=cells["old","skip"]
        z=cells["new","skip"]
        r=dict(zip(DIMS[:-2],key),ratio=x["ratio"],original_harm=x["harm"],original=x["material"],
               bounded=y["ratio"],remaining=y["material"],skip_vs_new=z["ratio"],fraction=x["fraction"])
        for i in ("1","2"):
            d=x["delta"+i]
            if d>0 and all(t["valid"] and t["stable"] for t in (x,y,z)):
                r["recovered"+i]=-z["delta"+i]/d
        r["split"]=cells["before_split","split"]["ratio"]
        r["causal"]=cells["split","causal"]["ratio"]
        for arm in TAGS:
            if arm!="old":
                r["vs_old_"+arm]=cells["old",arm]["ratio"]
        yield r


def main(root=RESULTS,dest=RESULTS/"tables"):
    verify()
    checks,traces=[],[]
    rows=[r for name in ("grid",*MODELS) for j in range(3)
          for r in parse(data(root/"long_prompt"/f"{name}-{j}.jsonl.gz"),checks,traces)]
    values=list(reduce_cells(rows))
    table=list(summary(values))
    joined=list(recover(table))
    assert len(joined)==67 and len(table)==64*len(LOCAL)+len(MODELS)*len(PAIRS)
    for name,items in (("checks",checks),("dispatch",traces),("raw",rows),("runs",values),
                       ("summary",table),("recovery",joined)):
        write_csv(dest/("long_"+name+".csv"),items)
    print("8K and controls",sum(not r["valid"] for r in checks),"invalid of",len(checks))


if __name__=="__main__":
    main()
