"""Report I separately. Confirm primary and control estimates from raw block pairs."""
import statistics as st

import numpy as np

from .build import HERE,RESULTS
from .design import read
from .ggml_design import inputs,phases
from .ggml_frame import CASES,revisions
from .graph_report import by
from .policies import strategy_rows,summarize
from .stats import data,write_csv,pair,bound

DEST=RESULTS/"tables"
ARMS=("aa","new","old")
PANELS=("anchor","repo","public")


def plan():
    cases={pr:inputs(pr) for pr in CASES}
    actual=read(HERE/"ggml_inputs.csv")
    allrows=[c for batch in cases.values() for c in batch]
    assert len(allrows)==439
    for row,test in zip(actual,allrows,strict=True):
        assert {k:v for k,v in row.items() if v!=""}=={k:str(v) for k,v in test.items()}
    assert len(read(HERE/"ggml_frame.csv"))==105
    for record in read(HERE/"ggml_origins.csv"):
        rows=cases[int(record["pr"])]
        assert [len(rows),sum(r["repo"] for r in rows),sum(bool(r["repo"]) for r in rows),
                sum(r["public"] for r in rows)]==[int(record[k]) for k in ("total","repo","unique","public")]
    return cases


def elapsed(row,arms=ARMS):
    assert row["prep"]=="evict" and row["inner"]==1
    s=row["samples"]
    assert sorted(s)==sorted(arms)
    assert len(row["order"])==31
    assert all(len(x)==31 and min(x)>0 for x in s.values())
    assert all(sorted(o)==sorted(arms) for o in row["order"])
    return s


def record(pr,trial,records,plans,build):
    assert records[0]["seed"]==472366+pr*3+trial
    assert records[1]["kind"]=="change" and not records[1]["smoke"]
    meta=records[1]["build"]
    for side in ("old","new"):
        assert {k:str(v) for k,v in meta[side].items()}==build[pr,side]
    assert meta["old"]["commands"]==meta["new"]["commands"]
    assert records[-2]["kind"]=="complete" and records[-2]["cases"]==len(plans)
    cells=by(records[2:-2],("index",))
    assert list(cells)[0]==(0,) and sorted(list(cells)[:17])==[(i,) for i in range(17)]
    assert len(cells)==len(plans)
    runs,nodes=[],[]
    for p in plans:
        i=p["index"]
        entries=cells[i,]
        assert all(r["pr"]==pr and r["run"]==trial for r in entries)
        tag=dict(pr=pr,run=trial,index=i)
        checks=[r for r in entries if r["kind"]=="check"]
        assert checks and checks[0]["stage"]=="initial"
        for chk in checks:
            ok=(all(a["wrong"]==0 for a in chk["vsref"].values()) and chk["pair"]["wrong"]==0
                and chk["intact"] and chk["aa_set"])
            assert chk["valid"]==ok
        valid=all(c["valid"] for c in checks)
        setup=[r for r in entries if r["kind"]=="setup"]
        times={r["phase"]:r for r in entries if r["kind"]=="time"}
        if setup:
            info,=setup
            assert set(times)==set(phases(p))
            assert entries[-1]["kind"]=="finish" and entries[-1]["valid"]==valid
            assert info["path"]==p["stratum"] and (info["rows"],info["width"])==(p["rows"],p["width"])
            assert set(info["nodes"])==(set(ARMS) if "graph" in times else set())
            assert len(checks)==1+len(times)+("graph" in times)
            for arm,launches in info["nodes"].items():
                assert any(not item["kind"] for item in launches)
                for j,item in enumerate(launches):
                    nodes.append(dict(**tag,arm=arm,j=j,**item))
        else:
            assert not valid and not times and entries[-1]["kind"]=="invalid"
        for ph in phases(p):
            row=dict(**tag,phase=ph,valid=int(valid),checks=len(checks),wrong=sum(
                not x["valid"] for x in checks),exact=int(all(x["pair"]["exact"] for x in checks)),
                ordered=int(all(x["pair"]["raw_exact"] for x in checks)),
                ref_error=sum(x["vsref"]["new"]["wrong"]>0 for x in checks),
                old_error=sum(x["vsref"]["old"]["wrong"]>0 for x in checks))
            if ph in times:
                s=elapsed(times[ph])
                a=pair(s["old"],s["aa"])
                row.update(**pair(s["old"],s["new"]),aa=a["ratio"],aalo=a["lo"],aahi=a["hi"],
                           lower16=bound(np.divide(s["new"],s["old"]),16),
                           wall_s=times[ph]["wall_s"],setup=info["elapsed"],seconds=entries[-1]["elapsed"])
            runs.append(row)
    return runs,nodes


def consolidate(runs,plans):
    for (pr,i,phase),items in sorted(by(runs,("pr","index","phase")).items()):
        a,b,c=sorted(items,key=lambda x:x["run"])
        assert (a["run"],b["run"],c["run"])==(0,1,2)
        row=dict(**plans[pr][i],phase=phase,valid=int(all(x["valid"] for x in items)),
                 exact=int(all(x["exact"] for x in items)),ordered=int(all(x["ordered"] for x in items)),
                 timed=sum("ratio" in x for x in items),seconds0=a.get("seconds"))
        for x in items:
            row["ratio"+str(x["run"])]=x.get("ratio")
        if row["valid"]:
            row.update(harmed=int(min(b["lo"],c["lo"])>1.2),
                       strict=int(min(b["lower16"],c["lower16"])>1.2),gain=int(max(b["hi"],c["hi"])<1/1.1),
                       alarm=int(a["ratio"]>1.2),lower=min(b["lo"],c["lo"]),upper=max(b["hi"],c["hi"]),
                       ratio=st.median(r["ratio"] for r in items),old_us=st.median(r["old_us"] for r in items),
                       new_us=st.median(r["new_us"] for r in items),delta=st.median(r["delta"] for r in items),
                       aa=max(abs(r["aa"]-1) for r in items),aa_harm=int(min(b["aalo"],c["aalo"])>1.2))
        yield row


def gate(ratios):
    speed=1/st.geometric_mean(ratios)
    worst=max(ratios)
    return dict(speed=speed,worst=worst,passed=int(speed>=1.10 and worst<=1.20),
                strict=int(worst<=1))


def status(rows,panel,diagnostics=False):
    assert len({r["pr"] for r in rows})==1
    pr=rows[0]["pr"]
    is_anchor=panel=="anchor"
    field="dev" if is_anchor else panel
    base=[x for x in rows if x[field]]
    alternatives=[x for x in rows if x["core"] and not x["dev"] and not x[field]]
    complete=len(alternatives)==16 and bool(base) and all(x["valid"] for x in base+alternatives)
    eligible=complete and (pr!=18362 or diagnostics)
    row=dict(study="ggml",id=pr,pr=pr,project="llama.cpp",gate=panel,diagnostic=int(pr==18362),
             selected=len(base),n_held=len(alternatives),complete=int(complete),eligible=int(eligible),
             harm=None,primary=0)
    if base and all(x["valid"] for x in base):
        passed=[]
        for r in range(3):
            result=gate([x["ratio"+str(r)] for x in base])
            passed.append(result["passed"])
            row.update({k+str(r):v for k,v in result.items()})
        row["primary"]=int(eligible and passed[0])
        row["stable"]=int(eligible and all(passed))
    if complete:
        row.update(harm=int(any(x["harmed"] for x in alternatives)),
                   harmful_inputs=sum(x["harmed"] for x in alternatives),
                   gains=sum(x["gain"] for x in alternatives),
                   aa_harms=sum(x["aa_harm"] for x in alternatives),
                   adjusted=int(any(x["strict"] for x in alternatives)),
                   worst=max(x["ratio"] for x in alternatives))
    return row,alternatives


def panels(tests,diagnostics=False):
    records=[]
    policies=[]
    for (pr,),items in sorted(by([x for x in tests if x["phase"]=="direct"],("pr",)).items()):
        for name in PANELS:
            row,held=status(items,name,diagnostics)
            if not row["selected"]:
                continue
            if name=="anchor" and row["primary"]:
                policies.extend(strategy_rows(row,held))
            records.append(row)
    return records,policies


def compare_published(tests):
    table={(r["pr"],r["index"]):r for r in tests if r["phase"]=="direct" and r["public"]}
    assert len(table)==16
    published=read(HERE/"ggml_public.csv")
    assert len(published)==22
    for (pr,gpu),group in sorted(by(published,("pr","device")).items()):
        settings=[table[int(pr),int(row["index"])] for row in group]
        assert len(settings)==sum(int(i[0]==int(pr)) for i in table)
        assert [tuple(int(e[k]) for k in ("n","m","y","z")) for e in group]==[
            tuple(t[k] for k in ("n","m","y","z")) for t in settings]
        ratios=[float(r["ratio"]) for r in group]
        row=dict(pr=pr,device=gpu,n=len(group),**gate(ratios),valid=sum(x["valid"] for x in settings))
        if row["valid"]==len(settings):
            for i in range(3):
                ratio=[x["ratio"+str(i)] for x in settings]
                g=gate(ratio)
                row.update({k+str(i):v for k,v in g.items()})
                row["reversed"+str(i)]=sum((x-1)*(z-1)<0 for x,z in zip(ratios,ratio))
        yield row


def context(tests):
    for (pr,i),rows in sorted(by(tests,("pr","index")).items()):
        if len(rows)<2:
            continue
        d,g=sorted(rows,key=lambda x:x["phase"])
        valid=d["valid"] and g["valid"]
        row=dict(pr=pr,index=i,valid=valid,core=d["core"],public=d["public"],repo=d["repo"])
        if valid:
            row.update(direct=d["ratio"],graph=g["ratio"],loss_direct=d["harmed"],loss_graph=g["harmed"],
                       flip=int((d["harmed"] and g["gain"]) or (g["harmed"] and d["gain"])))
        yield row


def timedsets():
    cases=plan()
    builds={(int(x["pr"]),x["side"]):x for x in read(RESULTS/"ggml_build.csv")}
    for pr,entry in revisions().items():
        for side in ("old","new"):
            assert builds[pr,side]["sha"]==entry[side]
    assert len(builds)==18 and len({r["cccl"] for r in builds.values()})==1
    runs,nodes=[],[]
    for pr in CASES:
        if pr==18930:
            assert not list((RESULTS/"ggml").glob("18930-*.jsonl.gz"))
            continue
        for t in range(3):
            a,b=record(pr,t,data(RESULTS/"ggml"/f"{pr}-{t}.jsonl.gz"),cases[pr],builds)
            runs.extend(a)
            nodes.extend(b)
    tests=list(consolidate(runs,cases))
    for x in tests:
        x["withdrawn"]=0
    # Retain every planned entry of the withdrawn PR, with no invented trials.
    for p in cases[18930]:
        for timer in phases(p):
            tests.append(dict(**p,phase=timer,valid=0,timed=0,withdrawn=1))
    assert sum(x["phase"]=="direct" for x in tests)==439
    gates,scores=panels(tests)
    enlarged,all_scores=panels(tests,diagnostics=True)
    assert scores==[x for x in all_scores if x["pr"]!=18362]
    groups=[]
    for group,name in [(gates,"primary"),(enlarged,"diagnostic_included")]:
        out=[x for x in group if x["gate"]=="anchor"]
        groups.extend(summarize(out,all_scores,name))
    exclude=[x for x in gates if x["gate"]=="anchor" and x["pr"]!=28713]
    groups.extend(summarize(exclude,all_scores,"exclude_28713"))
    skipped=[dict(pr=p["pr"],index=p["index"],rows=p["rows"],width=p["width"],core=p["core"],
                  reason="withdrawn" if p["pr"]==18930 else "unsupported capture",
                  mode="all" if p["pr"]==18930 else "graph") for pr in (18930,28713) for p in cases[pr]
             if pr==18930 or "graph" not in phases(p)]
    assert len(skipped)==19+75
    return dict(runs=runs,layouts=nodes,cells=tests,gates=gates,diagnostic=enlarged,skipped=skipped,
                strategy=all_scores,policies=groups,external=list(compare_published(tests)),
                context=list(context(tests)))


def scan():
    input_rows=inputs(18362)
    trials,labels,layouts=[],[],[]
    controls=(("old","aa"),("pre","old"),("old","fixed"),("early","fixed_fallback"),
              ("old","early"),("fixed","fixed_fallback"))
    names={"pre","old","aa","new","early","late","fixed_fallback","fixed"}
    arms=sorted(names)
    for t in range(3):
        records=data(RESULTS/"ggml_scan"/f"scan-{t}.jsonl.gz")
        assert records[0]["seed"]==1947110+t and not records[1]["smoke"]
        assert records[1]["build"]==read(RESULTS/"ggml_scan_build.csv")
        grouped=by(records[2:-2],("index",))
        assert len(grouped)==len(input_rows)==26
        for p in input_rows:
            idx=p["index"]
            rows=grouped[idx,]
            tags=dict(index=idx,run=t,**{k:p[k] for k in ("n","m","y","z")})
            assert all(all(x[k]==v for k,v in tags.items()) for x in rows)
            assert rows[0]["kind"]=="nodes" and set(rows[0]["meta"])==names
            for a,nodes in rows[0]["meta"].items():
                for j,layout in enumerate(nodes):
                    layouts.append(dict(**tags,arm=a,j=j,**layout))
            checks=[x for x in rows if x["kind"]=="check"]
            assert {(x["draw"],x["stage"]) for x in checks if x["draw"]>=0}=={
                (i,mode) for i in range(10) for mode in ("direct","graph")}
            assert rows[-1]["kind"]=="finish"
            passed=set.intersection(*(set(x["passed"]) for x in checks))
            eligible=set.intersection(*(set(x["passed"]) for x in checks if x["draw"]>=0))-{"late","new"}
            assert set(rows[-1]["accepted"])==passed and set(rows[-1]["considered"])==eligible
            for a in arms:
                for mode in ("direct","graph","after"):
                    group=[x for x in checks if x["stage"]==mode]
                    if group:
                        labels.append(dict(**tags,arm=a,phase=mode,draws=len(group),
                            passed=sum(a in x["passed"] for x in group),
                            equal_values=sum(x["pair"][a]["exact"] for x in group),
                            ref_bad=sum(x["vsref"][a]["wrong"]>0 for x in group),
                            max_wrong=max(x["vsref"][a]["wrong"] for x in group),
                            max_error=max((x["vsref"][a]["max_error"] for x in group
                                if x["vsref"][a]["max_error"] is not None),default=None)))
            times=[x for x in rows if x["kind"]=="time"]
            if {"old","aa"}<=eligible:
                assert len(checks)==21 and len(times)==1
                z=elapsed(times[0],eligible)
            else:
                assert len(checks)==20 and not times
                z={}
            for a,b in controls:
                use={a,b}<=z.keys()
                valid=use and {a,b}<=passed
                row=dict(**tags,baseline=a,arm=b,timed=int(use),valid=int(valid))
                if use:
                    row.update(pair(z[a],z[b]))
                trials.append(row)
    cells=[]
    dims=("index","n","m","y","z","baseline","arm")
    for key,members in sorted(by(trials,dims).items()):
        assert len(members)==3
        row=dict(zip(dims,key))
        row.update(timed=sum(x["timed"] for x in members),valid=sum(x["valid"] for x in members))
        if row["valid"]==3:
            a,b,c=members
            row.update(ratio=st.median(x["ratio"] for x in members),lower=min(b["lo"],c["lo"]),
                       upper=max(b["hi"],c["hi"]),delta=st.median(x["delta"] for x in members))
        cells.append(row)
    return dict(scan_pairs=trials,scan_cases=cells,scan_checks=labels,scan_layouts=layouts)


if __name__=="__main__":
    for name,rows in {**timedsets(),**scan()}.items():
        print(name,len(rows))
        if rows:
            write_csv(DEST/f"ggml_{name}.csv",rows)
