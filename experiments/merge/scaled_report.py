"""Compare inherited and scaled upstream tests and mathematically equivalent bit ranges."""
from hashlib import sha256
from statistics import median

import numpy as np

from .build import HERE,RESULTS
from .clean_code import summarize as binaries
from .design import read
from .graph_report import ROOT,by
from .radix_build import PAIRS,PR
from .radix_report import metadata,checksums,NODE_TAGS
from .scaled_build import COUNT,MANIFEST,TEXT
from .scaled_design import SOURCES,RNG,FAMILY,grid,draws,design,ends
from .stats import data,write_csv,interval,pair,lower_rank,bound

AXES=("panel","index","source","run","k","v","o","first","last","descending","n","offset","input_hash")
KEYS=("panel","index","phase","baseline","arm","range","end")
META=tuple(prefix+t for prefix in ("base_","new_") for t in NODE_TAGS)


def catalog():
    programs={}
    original={}
    for d in read(RESULTS/"radix_ci_builds.csv"):
        if d["extracted"]:
            assert d["commit"]==PR[d["arm"]]
            key=d["arm"],int(d["k"])
            original[key]=d
            programs["original",*key]=d["digest"]
    manifest=read(RESULTS/MANIFEST)
    assert len(set(x["extracted"] for x in manifest))==1
    for row in manifest:
        key=row["revision"],int(row["k"])
        ref=original[key]
        assert row["input"]==ref["extracted"]!=row["extracted"]
        assert row["helper"]==ref["helper"] and row["commit"]==ref["commit"]
        assert int(row["count"])==COUNT
        if row["arm"]=="measured":
            programs["million",*key]=row["binary"]
    assert len(programs)==8
    rebuilt=[]
    if len(manifest)>4:
        rebuilt=list(binaries(manifest,read(RESULTS/TEXT),{"scaled"}))
        assert len(rebuilt)==4
    return programs,rebuilt


def upstream(spec,programs):
    assert len(spec["cases"])==8
    for (source,bits),group in by(spec["cases"],("source","k")).items():
        a,b=sorted(group,key=lambda row:row["version"])
        assert (a["version"],b["version"])==("new","old")
        assert all(a[t]==b[t] for t in ("payload","rng","assertions","tests"))
        assert a["rng"]==RNG[spec["run"]] and a["assertions"] and a["tests"]>=2
        for t in group:
            assert programs[source,t["version"],bits]==t["binary"]
            yield dict(run=spec["run"],**t)


def inputs(panel,run,table,small=False):
    plans=list(design(panel))
    if not small:
        assert sorted(table)==list(range(len(plans)))
    expected={b:draws(run,b) for b in (5,8)}
    for idx,items in sorted(table.items()):
        spec=plans[idx]
        a=items[0]
        assert all(a[n]==v for n,v in spec.items())
        assert a["suite"]==panel and a["index"]==idx and a["run"]==run
        assert a["panel"]==("functional" if panel=="tests" else "bounded")
        assert all(all(t[n]==a[n] for n in AXES) for t in items)
        if panel=="tests":
            assert len(a["output_hash"])==len(a["input_hash"])==64
            assert all(t["output_hash"]==a["output_hash"] for t in items)
            if a["source"]=="million":
                assert a["n"]==COUNT
            else:
                assert 131072<=a["n"]<=262144
            assert a["offset"] in (0,1)
        else:
            assert sha256(expected[a["last"]][:a["n"]].tobytes()).hexdigest()==a["input_hash"]
        d={n:a[n] for n in AXES}
        d["panel"]=panel
        d["output_hash"]=a.get("output_hash")
        if panel=="tests":
            p=table[idx%36+36][0]
            assert p["offset"]==table[idx%36+72][0]["offset"]
            u=table[idx%36][0]
            assert p["n"]==u["n"]
            d["prefix_equal"]=int(u["input_hash"]==p["input_hash"])
            d["offset_equal"]=int(u["offset"]==p["offset"])
            assert not d["prefix_equal"] or u["output_hash"]==p["output_hash"]
        yield d,items


def simultaneous(values):
    rank=lower_rank(31,FAMILY)
    assert rank>0 and len(values)==31
    s=np.sort(values)
    return dict(rank=rank,strict_lo=float(s[rank-1]),strict_hi=float(s[-rank]))


def trials(d,setup,timer,valid,interactions):
    panel=d["panel"]
    z=timer["samples"]
    assert len(timer["order"])==31 and all(len(s)==31 for s in z.values())
    assert all(sorted(o)==sorted(z) for o in timer["order"])
    assert set(z)==set(setup["nodes"])==set(setup["required"])|{"aa"}
    assert timer["prep"]=="evict" and setup["elapsed"]>0 and timer["wall_s"]>0
    last,k=d["last"],d["k"]
    if panel=="tests":
        req=[("window",last,""),("full",k,"_full")]
    else:
        req=[("bits",c,"_"+str(c)) for c in ends(last,k)]
    assert len(z)==len(req)*4+1
    control=pair(z["old"+req[0][2]],z["aa"])
    stable=int(abs(control["delta"])<2 or 1/1.05<=control["ratio"]<=1.05)
    tag=dict(**d,phase=timer["phase"],valid=int(valid),stable=stable,aa_ratio=control["ratio"],
             aa_us=control["delta"],bench_s=timer["wall_s"],setup_s=setup["elapsed"])
    for base,new in PAIRS:
        anchor=None
        for window,width,suffix in req:
            a,c=base+suffix,new+suffix
            ratio=np.divide(z[c],z[a])
            extra={}
            for name,prefix in ((a,"base_"),(c,"new_")):
                extra.update({prefix+field:y for field,y in metadata(setup,name).items()})
            trial=dict(**tag,baseline=base,arm=new,range=window,end=width)
            yield dict(**trial,**pair(z[a],z[c]),**simultaneous(ratio),**extra)
            if anchor is None:
                anchor=a,c,ratio
            else:
                # Base width -> wider width. Pair every comparison within the same block.
                a0,c0,q=anchor
                row=dict(**trial)
                for name,series in (("old",np.divide(z[a],z[a0])),("new",np.divide(z[c],z[c0])),
                                    ("effect",ratio/q)):
                    mid,lo,hi=interval(series)
                    row.update({name:mid,name+"_lo":lo,name+"_hi":hi})
                interactions.append(row)


def parse(panel,run,programs,observed,checks,launches,interactions,small=False,root=RESULTS/"scaled"):
    records=data(root/f"{panel}-{run}.jsonl.gz")
    config=records[1]
    assert config["smoke"]==small and config["panel"]==panel and config["run"]==run
    checksums(config,RESULTS)
    if panel=="tests":
        observed.extend(upstream(config,programs))
    else:
        assert not config["cases"]
    table={k:v for (k,),v in by([x for x in records if "index" in x and x["kind"]!="complete"],("index",)).items()}
    for d,group in inputs(panel,run,table,small):
        tests=[v for v in group if v["kind"]=="check"]
        assert tests
        valid=all(t["valid"] for t in tests)
        for q in tests:
            assert q["valid"]==(all(q["correct"].values()) and q["intact"])
            checks.append(dict(**d,phase=q["phase"],valid=int(q["valid"]),intact=int(q["intact"]),**q["correct"]))
        clocks=[v for v in group if v["kind"]=="time"]
        if not clocks:
            assert not valid
            continue
        setup,=[v for v in group if v["kind"]=="setup"]
        assert {v["phase"] for v in tests}=={"initial","captured","direct","graph"}
        assert all(set(v["correct"])==set(setup["required"]) for v in tests)
        assert sorted(t["phase"] for t in clocks)==["direct","graph"]
        for arm,nodes in sorted(setup["nodes"].items()):
            assert nodes
            for j,node in enumerate(nodes):
                launches.append(dict(panel=panel,run=run,index=d["index"],arm=arm,j=j,**node))
        for t in clocks:
            yield from trials(d,setup,t,valid,interactions)


def triples(items):
    for keys,group in sorted(by(items,KEYS).items()):
        if len(group)<3:
            continue
        a,b,c=sorted(group,key=lambda x:x["run"])
        assert [x["run"] for x in (a,b,c)]==[0,1,2]
        valid=int(all(x["valid"] for x in group))
        clean=int(all(x["stable"] for x in (b,c)))
        row={k:a[k] for k in (*KEYS,"source","k","v","o","first","last","descending")}
        row.update(valid=valid,stable=clean,aa=max(abs(x["aa_ratio"]-1) for x in (b,c)),
                   n0=a["n"],n1=b["n"],n2=c["n"])
        if "ratio" in a:
            row.update(ratio=median(x["ratio"] for x in group),ratio0=a["ratio"],
                       ratio1=b["ratio"],ratio2=c["ratio"],
                       lower=min(b["lo"],c["lo"]),upper=max(b["hi"],c["hi"]),
                       strict_lo=min(b["strict_lo"],c["strict_lo"]),
                       strict_hi=max(b["strict_hi"],c["strict_hi"]),
                       floor=min(b["delta_lo"],c["delta_lo"]),
                       old_us=median(x["old_us"] for x in group),new_us=median(x["new_us"] for x in group),
                       delta=median(x["delta"] for x in group),alarm=int(valid and a["ratio"]>1.2))
            for f in META:
                row[f]=a[f] if a[f]==b[f]==c[f] else "varies"
            loss=valid and row["lower"]>1.2
            row.update(harmed=int(loss),gain=int(valid and row["upper"]<1/1.1),
                       adjusted=int(valid and row["strict_lo"]>1.2),
                       adjusted_gain=int(valid and row["strict_hi"]<1/1.1),
                       harm2=int(loss and row["floor"]>2))
        else:
            for f in ("old","new","effect"):
                row.update({f:median(x[f] for x in group),f+"_lo":min(x[f+"_lo"] for x in (b,c)),
                            f+"_hi":max(x[f+"_hi"] for x in (b,c))})
        yield row


def joint(items):
    """Simultaneous envelope over both code pairs. Do not treat pairs as i.i.d."""
    keys=("panel","index","phase","range","end")
    for _,group in sorted(by(items,keys).items()):
        a,b=sorted(group,key=lambda x:x["arm"],reverse=True)
        assert (a["arm"],b["arm"])==("new","merge")
        common={k:a[k] for k in (*keys,"source","k","v","o","first","last","descending","n0","n1","n2")}
        row=dict(**common,ratio=a["ratio"],replica=b["ratio"],
                 lower=min(a["lower"],b["lower"]),upper=max(a["upper"],b["upper"]),
                 strict_lo=min(a["strict_lo"],b["strict_lo"]),strict_hi=max(a["strict_hi"],b["strict_hi"]),
                 floor=min(a["floor"],b["floor"]),aa=max(a["aa"],b["aa"]))
        for k in ("valid","stable","harmed","gain","adjusted","adjusted_gain","harm2","alarm"):
            row[k]=min(a[k],b[k])
        yield row


def lengths(items):
    """Ratios of effects across separately timed lengths, using interval arithmetic."""
    tests=[x for x in items if x["panel"]=="tests"]
    keys=("phase","k","first","last","descending","range")
    for key,group in sorted(by(tests,keys).items()):
        sources={x["source"]:x for x in group}
        if "million" not in sources:
            continue
        large=sources["million"]
        for s in SOURCES[:2]:
            if s not in sources:
                continue
            small=sources[s]
            assert large["index"]%36==small["index"]%36
            valid=min(large["valid"],small["valid"])
            stable=min(large["stable"],small["stable"])
            lo=large["strict_lo"]/small["strict_hi"]
            hi=large["strict_hi"]/small["strict_lo"]
            yield dict(zip(keys,key),index=large["index"]%36,source=s,valid=valid,stable=stable,
                       short=small["ratio"],long=large["ratio"],short_harm=small["harmed"],
                       long_harm=large["harmed"],short_lo=small["strict_lo"],short_hi=small["strict_hi"],
                       long_lo=large["strict_lo"],long_hi=large["strict_hi"],effect_lo=lo,effect_hi=hi,
                       positive=int(valid and lo>1),negative=int(valid and hi<1))


def report(dest=ROOT):
    programs,rebuilt=catalog()
    design_rows=list(grid())
    saved=read(HERE/"scaled_grid.csv")
    assert all(all(str(r[k])==v for k,v in savedrow.items() if v)
               for r,savedrow in zip(design_rows,saved,strict=True))
    cases,checks,nodes,interactions=[],[],[],[]
    runs=[x for panel in ("tests","bounded") for run in range(3)
          for x in parse(panel,run,programs,cases,checks,nodes,interactions)]
    cells=list(triples(runs))
    pool=list(joint(cells))
    assert len(cases)==24
    assert len(pool)<=FAMILY//8
    out=dict(cases=cases,checks=checks,nodes=nodes,runs=runs,cells=cells,joint=pool,
             length=list(lengths(pool)),interaction_runs=interactions,interactions=list(triples(interactions)))
    if rebuilt:
        out["rebuild"]=rebuilt
    for name,table in out.items():
        write_csv(dest/f"scaled_{name}.csv",table)
    print("Scaled settings",len(pool),"failed checks",sum(not x["valid"] for x in checks),
          "unstable",sum(not x["stable"] for x in pool))


if __name__=="__main__":
    report()
