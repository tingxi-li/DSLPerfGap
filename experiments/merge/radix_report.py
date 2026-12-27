"""Offline comparison of A100 data in CUB #12763, tests and controlled sweeps."""
from collections import Counter
from hashlib import sha256
import json
from statistics import median,geometric_mean
import numpy as np

from .build import HERE,RESULTS
from .design import read,rank_grid
from .graph_report import ROOT,by
from .policies import uniform_count,first_alarms,COUNTS,FIXED
from .radix_build import PR,PAIRS
from .radix_design import plan,windows
from .radix_evidence import verify as evidence
from .stats import pair,interval,bound,data,write_csv

PRIMARY = ("old","new")
N = {"reported":208,"functional":36,"controlled":464}
KEYS = ("panel","index","phase","baseline","arm")
DIMS = ("k","o","v","first","last","descending","entropy")
STAT = ("ratio","delta","old_us","new_us")
NODE_TAGS = ("nodes","kernels","blocks","names","workspace")


def sha(file):
    return sha256(file.read_bytes()).hexdigest()


def checksums(request,repo):
    assert request["revisions"] == PR
    for name, digest in request["builds"].items():
        assert sha(repo/name)==digest


def cases_upstream(note,repo):
    hashes={r["binary"]:r["digest"] for r in read(repo/"radix_ci_builds.csv")}
    for (width,), instances in by(note["cases"], ("k",)).items():
        assert sorted(i["version"] for i in instances)==["new","old"]
        for key in ("payload","tests","assertions","rng"):
            assert len({x[key] for x in instances})==1
        for x in instances:
            assert hashes[f'cases_{x["version"]}_{width}']==x["binary"]
            assert x["assertions"]>0 and x["tests"]>=2
            yield dict(run=note["run"],**x)


def metadata(row,arm):
    nodes=row["nodes"].get(arm,[])
    kernels=[n for n in nodes if n["kind"]==0]
    counts=Counter(node["kernel"] for node in kernels)
    return dict(nodes=len(nodes) if nodes else None,kernels=len(kernels) if nodes else None,
                blocks=sum(np.prod(n["grid"]) for n in kernels) if nodes else None,
                names=json.dumps(dict(counts),sort_keys=True,separators=(",",":")) if nodes else None,
                workspace=row["required"].get(arm))


def comparisons(z):
    yield "old","aa"
    yield "old","new"
    if "parent" in z:
        yield "parent","merge"
    if "old_full" in z:
        for a,b in PAIRS:
            yield a+"_full",b+"_full"
            yield a+"_full",a
            yield b+"_full",b


def effects(axes,x,setup,valid):
    z=x["samples"]
    assert len(x["order"])==31 and all(len(y)==31 for y in z.values())
    assert all(sorted(seq)==sorted(z) for seq in x["order"])
    assert x["prep"]=="evict" and x["wall_s"]>0
    ref=pair(z["old"],z["aa"])
    aa=int(abs(ref["delta"])<2 or 1/1.05<=ref["ratio"]<=1.05)
    common=dict(**axes,phase=x["phase"],valid=valid,stable=aa,aa_ratio=ref["ratio"],
                aa_us=ref["delta"],bench_s=x["wall_s"],setup_s=setup["elapsed"])
    for a,b in comparisons(z):
        record=pair(z[a],z[b])
        tail=bound(np.divide(z[b],z[a]),2*N[axes["panel"]])
        tags={}
        for p,k in (("base_",a if a!="aa" else "old"),("new_",b if b!="aa" else "old")):
            tags.update({p+n:v for n,v in metadata(setup,k).items()})
        yield dict(**common,baseline=a,arm=b,**record,tail=tail,**tags)
    if "old_full" in z:
        for a,b in PAIRS:
            # Paired interaction comparing change on this test with change at
            # full width, holding N, keys, offset and direction fixed.
            values=np.divide(z[b],z[a])/np.divide(z[b+"_full"],z[a+"_full"])
            med,lo,hi=interval(values)
            yield dict(**common,baseline=a+"_effect_full",arm=b+"_effect_window",
                       ratio=med,lo=lo,hi=hi,tail=bound(values,2*N[axes["panel"]]))


def parse(rows,layout,checked,launches,upstream,root=RESULTS,smoke=False):
    config=rows[1]
    assert config["smoke"]==smoke
    checksums(config,root)
    panel=config["panel"]
    if panel=="functional":
        upstream.extend(cases_upstream(config,root))
        assert len(config["cases"])==4
    entries=by([r for r in rows if "index" in r and r["kind"]!="complete"],("index",))
    assert smoke or {k[0] for k in entries}==set(range(N[panel])),panel
    for (j,),group in sorted(entries.items()):
        design=layout[panel,j]
        a=group[0]
        for k in DIMS:
            assert a[k]==design[k],(j,k)
        assert all(v[k]==a[k] for v in group for k in (*DIMS,"n","offset"))
        if panel!="functional":
            assert a["n"]==design["n"] and a["offset"]==0
        else:
            assert 2**17<=a["n"]<=2**18 and a["offset"] in (0,1)
            assert len(a["input_hash"])==len(a["output_hash"])==64
        axes={k:a[k] for k in ("panel","index","run","group","n","offset",*DIMS)}
        axes["requested"]=a["last"]-a["first"]
        times=[v for v in group if v["kind"]=="time"]
        checks=[v for v in group if v["kind"]=="check"]
        assert checks
        ok=all(q["valid"] for q in checks)
        for row in checks:
            checked.append(dict(**axes,phase=row["phase"],input_hash=a.get("input_hash"),
                                output_hash=a.get("output_hash"),valid=row["valid"],
                                intact=row["intact"],**row["correct"]))
        if not times:
            assert not ok
            continue
        setup,=[v for v in group if v["kind"]=="setup"]
        assert all(set(t["samples"])==set(setup["required"])|{"aa"} for t in times)
        assert sorted(v["phase"] for v in times)==(["direct"] if panel=="reported" else ["direct","graph"])
        if panel!="reported":
            assert setup["nodes"].keys()==times[0]["samples"].keys()
            for arm,records in sorted(setup["nodes"].items()):
                for count,r in enumerate(records):
                    launches.append(dict(**axes,arm=arm,ordinal=count,**r))
        for timing in times:
            yield from effects(axes,timing,setup,int(ok))


def summarize(rows,info):
    for key,group in sorted(by(rows,KEYS).items()):
        ordered=sorted(group,key=lambda d:d["run"])
        if len(ordered)!=3:
            # Incomplete comparisons remain in checks and runs, never valid.
            assert len({d["run"] for d in ordered})==len(ordered)
            continue
        a,b,c=ordered
        assert [d["run"] for d in ordered]==[0,1,2]
        panel=a["panel"]
        valid=min(d["valid"] for d in ordered)
        held=ordered[1:]
        lo,hi=min(d["lo"] for d in held),max(d["hi"] for d in held)
        row=dict(zip(KEYS,key),valid=valid,stable=min(d["stable"] for d in held),
                 n0=a["n"],n1=b["n"],n2=c["n"],**{k:a[k] for k in (*DIMS,"requested")})
        row.update(ratio=median(d["ratio"] for d in ordered),ratio0=a["ratio"],ratio1=b["ratio"],
                   ratio2=c["ratio"],lower=lo,upper=hi,alarm=int(a["valid"] and a["ratio"]>1.2),
                   harmed=int(valid and lo>1.2),gain=int(valid and hi<1/1.10),
                   adjusted=int(valid and min(d["tail"] for d in held)>1.2),
                   aa=max(abs(d["aa_ratio"]-1) for d in held),
                   seconds0=a["bench_s"],setup0=a["setup_s"])
        if "delta" in a:
            for k in ("old_us","new_us","delta"):
                row[k]=median(x[k] for x in ordered)
            row.update(harm2=int(row["harmed"] and min(x["delta_lo"] for x in held)>2))
            for p in ("base_","new_"):
                for field in NODE_TAGS:
                    values=[x[p+field] for x in ordered]
                    row[p+field]=values[0] if len(set(values))==1 else "varies"
        if panel=="reported":
            base=info[row["index"]]
            row.update(reported=float(base["reported_ratio"]),field_line=base["line"],note=base["note"])
            row.update(gap_pp=100*(row["ratio"]-row["reported"]))
        yield row


def gates(summary):
    focus=[r for r in summary if r["panel"]=="reported" and r["baseline"]=="old" and r["arm"]=="new"]
    for k in (None,8,16):
        for role in ("both","keys","pairs"):
            for portion in ("all","small"):
                test=lambda row: ((k is None or row["k"]==k) and
                                  (role=="both" or (role=="keys")==bool(row["v"]==0)) and
                                  (portion=="all" or row["n0"]==65536))
                grid=[r for r in focus if test(r)]
                denominator=sum(test({**r,"n0":r["n"]}) for r in plan() if r["panel"]=="reported")
                for i,tag in enumerate(("reported","ratio0","ratio1","ratio2","ratio")):
                    if not grid:
                        continue
                    data=[r[tag] for r in grid]
                    gain=1/geometric_mean(data)
                    valid=int(denominator==len(data) and all(r["valid"] for r in grid))
                    yield dict(width=k,role=role,subset=portion,source=tag,planned=denominator,observed=len(data),
                               valid=valid,gain=gain,worst=max(data),slower=sum(z>1 for z in data),
                               loss=sum(z>1.2 for z in data),
                               admitted=int(valid and gain>=1.10 and max(data)<=1.2))


def match(summary):
    rows=[r for r in summary if r["panel"]!="reported"]
    for key,group in sorted(by(rows,("panel","index","phase")).items()):
        table={(r["baseline"],r["arm"]):r for r in group}
        x=table["old","new"]
        y=table["parent","merge"]
        r=dict(x,merge_ratio=y["ratio"],merge_lower=y["lower"],merge_upper=y["upper"],
               merge_harm=y["harmed"],merge_harm2=y["harm2"])
        r.update(replicated=int(x["harmed"] and y["harmed"] and x["stable"]),
                 strict=int(x["harmed"] and x["stable"] and x["adjusted"] and x["harm2"]
                            and y["harmed"] and y["adjusted"] and y["harm2"]))
        if x["panel"]=="functional":
            full=table["old_full","new_full"]
            interact=table["old_effect_full","new_effect_window"]
            r.update(full_ratio=full["ratio"],full_lower=full["lower"],full_upper=full["upper"],
                     full_gain=full["gain"],flip=int(full["gain"] and x["harmed"]),
                     interaction=interact["ratio"],interaction_lower=interact["lower"],
                     interaction_upper=interact["upper"],full_nodes=full["new_nodes"])
        yield r


def policy(matched):
    for phase in ("direct","graph"):
        rows=[r for r in matched if r["panel"]=="functional" and r["phase"]==phase]
        if len(rows)!=36 or not all(r["valid"] for r in rows):
            continue
        cases=[dict(rows=1,span=1,width=8,stratum="multiple",index=-1)]
        for r in rows:
            s=r["requested"]
            cases.append(dict(rows=r["n0"],span=1,width=s,index=r["index"],
                              stratum="copy" if not s else "one" if s<=(5 if r["k"]==8 else 7) else "multiple"))
        rank_grid(cases)
        eligible=cases[1:]
        front=[i for k in (8,16) for i,row in enumerate(rows)
               if row["k"]==k and row["first"]==0 and row["last"]==k//3 and not row["descending"]]
        assert len(front)==2
        others=sorted(set(range(len(rows)))-set(front),key=lambda i:eligible[i]["path"])
        alarms=[r["alarm"] for r in rows]
        labels=[r["harmed"] for r in rows]
        costs=[r["seconds0"] for r in rows]
        for name in (*FIXED,"low_bits","uniform"):
            for budget in COUNTS:
                tested=[]
                if name=="uniform":
                    metrics=uniform_count(alarms,labels,costs,budget)
                else:
                    order=front+others if name=="low_bits" else sorted(range(len(rows)),key=lambda i:eligible[i][name])
                    metrics=first_alarms(np.asarray([order]),alarms,labels,costs,"queries",budget)
                    tested=[rows[j]["index"] for j in order[:budget]]
                yield dict(phase=phase,strategy=name,budget=budget,inputs=json.dumps(tested),**metrics)


def groups(records):
    for (panel,phase,k,v),subset in by(records,("panel","phase","k","v")).items():
        for level,selected in [("all",subset)]+[(name,rs) for (name,),rs in
                                by(subset,("requested",)).items()]:
            ok=[x for x in selected if x["valid"]]
            r=dict(panel=panel,phase=phase,k=k,v=v,bits=level,rows=len(selected),valid=len(ok))
            if ok:
                r.update(median=median(x["ratio"] for x in ok),worst=max(x["ratio"] for x in ok),
                         **{f:sum(x[f] for x in ok) for f in
                            ("gain","harmed","harm2","replicated","strict","stable","adjusted")})
                if panel=="functional":
                    r.update(flips=sum(x["flip"] for x in ok))
            yield r


def report(root=RESULTS,dest=ROOT):
    evidence()
    grid=list(plan())
    layout={(r["panel"],r["index"]):r for r in grid}
    assert len(layout)==708
    for a,b in zip(grid,read(HERE/"radix_grid.csv"),strict=True):
        assert all(str(v)==b[k] for k,v in a.items())
    info={i:x for i,x in enumerate(y for y in read(HERE/"radix_public.csv") if y["affected"]=="1")}
    checks,launches,units=[],[],[]
    runs=[r for p in N for j in range(3)
          for r in parse(data(root/"radix"/f"{p}-{j}.jsonl.gz"),layout,checks,launches,units,root)]
    summary=list(summarize(runs,info))
    matched=list(match(summary))
    for tag,rows in (("runs",runs),("checks",checks),("nodes",launches),("unit",units),
                     ("summary",summary),("grid",matched),("gates",list(gates(summary))),
                     ("policies",list(policy(matched))),("groups",list(groups(matched)))):
        if rows:
            write_csv(dest/f"radix_{tag}.csv",rows)
    print("Radix",len(runs),"contrasts",len(matched),"follow-ups",sum(not r["valid"] for r in checks),"invalid")


if __name__=="__main__":
    report()
