"""Offline analysis of the paired read/write controls in SPLIT.md."""
from collections import Counter
import json
from statistics import median

from .build import RESULTS
from .design import read
from .graph_report import ROOT,by
from .split_build import VARIANTS
from .split import ARMS,grid
from .stats import data,pair,interval,write_csv

PAIRS=tuple(("old",k) for k in (*ARMS[1:],"aa"))+(
      ("write","new"),("read","new"),("extracted_old","extracted_new"),
      ("read","extracted_new"),("new","extracted_new"),("new","width4"),("new","width8"),
      ("new","consecutive"),("new","striped"),("consecutive","striped"))


def inventory(root,dest):
    libs=read(root/"split_binary.csv")
    chunks=read(root/"split_sections.csv")
    groups=by(chunks,("arm","copy"))
    info={k:v for (k,),v in by(libs,("arm",)).items()}
    assert set(info)==set(ARMS) and len(libs)==len(ARMS)+len(VARIANTS)
    builds=[]
    for k in VARIANTS:
        a,b=sorted(info[k],key=lambda x:x["copy"])
        assert a["copy"]=="measured" and b["copy"]=="rebuilt"
        assert a["inputs"]==b["inputs"] and len(json.loads(a["inputs"]))==5
        assert a["compile"]==b["compile"] and a["path"]!=b["path"]
        def parts(r):
            p=groups[k,r["copy"]]
            assert len(p)==int(r["sections"])
            return Counter((x["symbol"],x["text"],x["size"]) for x in p)
        x,y=map(parts,(a,b))
        assert x==y and x.total()>0
        builds.append(dict(arm=k,n=x.total(),identical=(x&y).total(),binary=int(a["binary"]==b["binary"]),
                           host=int(a["host"]==b["host"])))
    write_csv(dest/"split_rebuild.csv",builds)

    raw=read(root/"split_sass.csv")
    assert len(raw)==6*len(ARMS)
    mapping={}
    for (arm,),rows in by(raw,("arm",)).items():
        for r in rows:
            parts=groups[arm,"measured"]
            item,=[x for x in parts if x["symbol"]==r["symbol"]]
            assert item["arch"]=="80" and (r["text"],r["size"])==(item["text"],item["size"])
            assert all(int(r[k])>0 for k in ("first_bar","ldg_before","ldg_other"))
            mapping[arm,r["dtype"],r["symmetric"]]=r
    assert len(mapping)==len(raw)
    out=[]
    for (left,right) in [("old","extracted_old"),("new","extracted_new"),("read","extracted_new"),
                         ("old","write"),("read","new"),("consecutive","striped")]:
        for sym in ("0","1"):
            for kind in ("fp16","bf16","fp32"):
                a,b=[mapping[arm,kind,sym] for arm in (left,right)]
                assert a["symbol"]==b["symbol"]
                row=dict(baseline=left,arm=right,dtype=kind,symmetric=sym,equal=int(a["text"]==b["text"]))
                for col in ("size","ldg_before","ldg_other","wide_before","opcodes"):
                    row["left_"+col]=a[col]
                    row["right_"+col]=b[col]
                out.append(row)
    write_csv(dest/"split_code.csv",out)
    return {r["arm"]:r["binary"] for r in libs if r["copy"]=="measured"}


def factorial(v):
    # Compute within timing blocks. Do not take a contrast of four sample medians.
    x=[100*(b-a-c+d)/d for a,b,c,d in zip(v["read"],v["new"],v["write"],v["old"],strict=True)]
    z,lo,hi=interval(x)
    return dict(interaction_pp=z,low=lo,high=hi)


def classify(v):
    a,b,c=sorted(v,key=lambda r:r["run"])
    assert (a["run"],b["run"],c["run"])==(0,1,2)
    same=all(x["valid"] for x in v)
    stable=all(x["stable"] for x in v)
    valid=same and stable
    lo,hi=min(b["lo"],c["lo"]),max(b["hi"],c["hi"])
    return dict(agree=int(same),stable=int(stable),valid=int(valid),
                old_us=median(x["old_us"] for x in v),new_us=median(x["new_us"] for x in v),
                ratio=median(x["ratio"] for x in v),lower=lo,upper=hi,
                ratio0=a["ratio"],ratio1=b["ratio"],ratio2=c["ratio"],
                harm=int(valid and lo>1.20),gain=int(valid and hi<1/1.10),
                earlier=int(valid and hi<1),later=int(valid and lo>1),
                close=int(valid and lo>1/1.05 and hi<1.05))


def unpack(records,idx,cell,arms,run):
    inputs=[q for q in records if q["kind"]=="input"]
    assert len(inputs)==1 and all(all(r[k]==v for k,v in cell.items()) for r in records)
    r=inputs[0]
    assert r["enabled"]==int(cell["offset"]==0 and cell["h"]%16==0)
    assert r["residue"]==cell["offset"]*(4 if cell["dtype"]=="float32" else 2)
    assert sum(q["kind"]=="verified" and q["immutable"] for q in records)==1
    checks={q["arm"]:q for q in records if q["kind"]=="check"}
    assert checks.keys()==arms and sum(q["kind"]=="check" for q in records)==len(arms)
    valid={a:all(c[f] for f in ("value","scale","parent_value","parent_scale")) for a,c in checks.items()}
    assert valid=={a:c["valid"] for a,c in checks.items()}
    times=[x for x in records if x["kind"]=="time"]
    assert sorted(t["prep"] for t in times)==["evict","repeat"]
    results,interactions=[],[]
    for t in times:
        v=t["samples"]
        assert v.keys()==arms and all(len(x)==31 for x in v.values())
        assert len(t["order"])==31 and all(set(row)==arms and len(row)==len(arms) for row in t["order"])
        aa=pair(v["old"],v["aa"])
        stable=int(1/1.05<aa["ratio"]<1.05 or abs(aa["delta"])<2)
        tag=dict(index=idx,**cell,enabled=r["enabled"],prep=t["prep"],run=run,stable=stable)
        interactions.append(dict(**tag,valid=int(all(valid[k] for k in ("old","aa","read","write","new"))),
                                 **factorial(v)))
        for a,b in PAIRS:
            ok=int(valid[a] and valid[b] and valid["old"] and valid["aa"])
            results.append(dict(**tag,baseline=a,arm=b,valid=ok,**pair(v[a],v[b])))
    return r["checksum"],results,interactions


def report(root=RESULTS,dest=ROOT):
    hashes=inventory(root,dest)
    arms=set((*ARMS,"aa"))
    results,interactions=[],[]
    for run in range(3):
        log=data(root/"split"/f"grid-{run}.jsonl.gz")
        assert log[0]["seed"]==3097813+run and not log[1]["smoke"] and log[1]["binary"]==hashes
        assert all(z["pr"]==20331 and z["run"]==run for z in log[1:])
        groups=by([z for z in log if "index" in z],("index",))
        hashes_input={}
        for i,meta in enumerate(grid()):
            key,rows,effects=unpack(groups.pop((i,)),i,meta,arms,run)
            assert hashes_input.setdefault((meta["t"],meta["h"]),key)==key
            results.extend(rows)
            interactions.extend(effects)
        assert not groups and len(hashes_input)==12
    assert len(results)==len(PAIRS)*len(interactions)==3*2*42*len(PAIRS)
    write_csv(dest/"split_interactions.csv",interactions)
    write_csv(dest/"split_runs.csv",results)
    fields=("index","t","h","offset","dtype","enabled","prep","baseline","arm")
    summary=[dict(zip(fields,k),**classify(group)) for k,group in by(results,fields).items()]
    write_csv(dest/"split_summary.csv",summary)
    stats=[]
    for (prep,dtype,base,arm),items in by(summary,("prep","dtype","baseline","arm")).items():
        for category in ("all","aligned","negative"):
            chosen=[x for x in items if category=="all" or x["enabled"]==int(category=="aligned")]
            assert len(chosen)==dict(all=14,aligned=8,negative=6)[category]
            ok=[x for x in chosen if x["valid"]]
            stats.append(dict(prep=prep,dtype=dtype,baseline=base,arm=arm,category=category,
                              n=len(chosen),valid=len(ok),ratio=median(x["ratio"] for x in ok) if ok else None,
                              **{m:sum(x[m] for x in ok) for m in ("harm","gain","close","earlier","later")}))
    write_csv(dest/"split_counts.csv",stats)


if __name__=="__main__":
    report()
