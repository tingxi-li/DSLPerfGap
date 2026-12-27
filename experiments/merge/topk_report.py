"""Offline TOP_K bridge from the project binary to ON and OFF launchers."""
from collections import Counter
import csv
from itertools import product
import re
from statistics import median,geometric_mean

import numpy as np

from .build import HERE,RESULTS
from .design import read
from .graph_report import ROOT,by
from .ggml_report import elapsed
from .stats import data,write_csv,pair,bound
from .topk_build import BASE,CCCL,THRESHOLD,ROW_THRESHOLD
from .topk_wide import MANIFEST,ARMS,WIDTH_THRESHOLD
from .topk_design import CONFIG,SETTINGS,SELECT,grid,arms,native_cases,sequence

FMT="test_time build_commit backend_name op_name op_params test_mode supported passed error_message time_us flops bandwidth_gb_s memory_kb n_runs device_description backend_reg_name".split()
DEPTH=330
MEMBERS=("original","repo","core","added","sampler","matched","control")
DIMS=("index","n","m","k","dev",*MEMBERS)


def compiled():
    table={x["arm"]:x for x in read(RESULTS/MANIFEST)}
    assert len(table)==5 and set(table)==set(ARMS)
    assert len({q["wrapper"] for q in table.values()})==5
    for arm,d in table.items():
        side,change=ARMS[arm]
        assert d["backend"]==side and d["revision"]==BASE[side]
        assert d["cccl"]==CCCL and d["graphs"]=="1" and d["test"]!=d["limited"]
        assert d["threshold"]==("" if change is None else str(change))
        assert d["knob"]==("" if change is None else ROW_THRESHOLD if arm=="sort" else WIDTH_THRESHOLD if arm=="wide" else THRESHOLD)
        assert d["cap"]!=d["stock"] and d["cap"]==table[side]["cap"] and d["stock"]==table[side]["stock"]
        for col in ("arch","commands","test","limited"):
            assert d[col]==table["new"][col]
        for col in ("source","wrapper","stock","cap","test","limited","commands"):
            assert len(d[col])==64
    return table


def results(text):
    # Read the literal fields printed by the test runner as data. No SQL execution.
    start="INSERT INTO test_backend_ops ("+", ".join(FMT)+") VALUES ("
    for line in text.splitlines():
        if "INSERT INTO test_backend_ops " not in line:
            continue
        assert line.startswith(start) and line.endswith(");"),line[:200]
        fields,=csv.reader([line[len(start):-2]],quotechar="'",skipinitialspace=True,strict=True)
        entry=dict(zip(FMT,fields,strict=True))
        assert entry["op_name"]=="TOP_K" and entry["test_mode"] in ("test","perf")
        assert entry["supported"] in ("0","1") and entry["passed"] in ("0","1")
        if int(entry["supported"]):
            assert entry["backend_name"]=="CUDA0"
        spec=re.fullmatch(r"type=([^,]+),ne=\[(\d+),(\d+),(\d+),(\d+)\],k=(\d+),ties=(\d+)(?:,inf=1)?",entry["op_params"])
        assert spec,entry["op_params"]
        dims=dict(zip(("n","m","y","z","k","ties"),map(int,spec.groups()[1:])))
        yield dict(**entry,**dims,dtype=spec[1],inf=int(entry["op_params"].endswith(",inf=1")),
                   valid=int(entry["supported"]=="1" and entry["passed"]=="1"))


def records(panel,run,manifest):
    rows=data(RESULTS/"topk"/f"{panel}-{run}.jsonl.gz")
    assert rows[0]["seed"]==7883071+run
    assert rows[1]["builds"]==manifest and not rows[1]["smoke"]
    assert rows[-2]["kind"]=="complete"
    assert all(r["panel"]==panel and r["run"]==run for r in rows[1:-1])
    return rows[2:-2]


def native(manifest,cases):
    tests,raw,invocations,pairs=[],[],[],[]
    where={(r["n"],r["m"],r["k"]):r for r in cases if not r["control"]}
    for panel,r in (("test",0),("perf",0),("perf",1),("perf",2)):
        todo=("test",) if panel=="test" else SETTINGS[r:]+SETTINGS[:r]
        payload=records(panel,r,manifest)
        assert [(p["mode"],p["side"]) for p in payload]==[(m,s) for m in todo for s in sequence(m,r)]
        for mode in todo:
            runs={}
            for p in [p for p in payload if p["mode"]==mode]:
                side=p["side"]
                assert p["kind"]=="project" and (p["cap"],p["disable"])==CONFIG[mode]
                assert p["args"]==[panel,"-b","CUDA0","-o","TOP_K","--output","sql"]+(
                    [] if panel=="test" else ["-p",SELECT])
                trials=list(results(p["stdout"]))
                assert trials and all(q["test_mode"]==panel for q in trials)
                meta=dict(run=r,mode=mode,side=side)
                invocations.append(dict(**meta,observed=len(trials),supported=sum(int(q["supported"]) for q in trials),
                         passed=sum(q["valid"] for q in trials),code=p["returncode"],seconds=p["elapsed"]))
                if panel=="test":
                    tests.extend(dict(**meta,record=j,**q) for j,q in enumerate(trials))
                    continue
                assert p["returncode"]==0
                seen=Counter()
                for entry in trials:
                    key=(entry["n"],entry["m"],entry["k"])
                    seen[key]+=1
                    assert entry["ties"]==entry["inf"]==0 and entry["y"]==entry["z"]==1
                    assert not entry["valid"] or (float(entry["time_us"])>0 and int(entry["n_runs"])>0)
                    row=dict(**meta,index=where[key]["index"],occurrence=seen[key],**entry)
                    raw.append(row)
                    runs.setdefault((key,side),[]).append(row)
                assert seen==native_cases(),seen
            if panel=="test":
                continue
            for key in sorted(native_cases()):
                p=where[key]
                row={k:p[k] for k in DIMS}
                vals=[runs[key,side] for side in ("old","new")]
                ok=all(item["valid"] for sample in vals for item in sample)
                if ok:
                    a,b=(median(float(x["time_us"]) for x in sample) for sample in vals)
                    row.update(old_us=a,new_us=b,ratio=b/a)
                pairs.append(dict(**row,mode=mode,run=r,valid=int(ok),duplicates=len(vals[0])))
    assert len(invocations)==20 and len(pairs)==378 and len(raw)==792
    assert len({x["op_params"] for x in tests})>0
    assert Counter(x["op_params"] for x in tests if x["side"]=="old")==Counter(
        x["op_params"] for x in tests if x["side"]=="new")
    return tests,raw,invocations,pairs


def native_summary(items):
    for _,group in sorted(by(items,("mode","index")).items()):
        a,b,c=sorted(group,key=lambda x:x["run"])
        assert [x["run"] for x in (a,b,c)]==[0,1,2]
        row={k:a[k] for k in (*DIMS,"mode","duplicates")}
        ok=all(x["valid"] for x in group)
        if ok:
            rat=[t["ratio"] for t in (a,b,c)]
            row.update(ratio0=rat[0],ratio1=rat[1],ratio2=rat[2],ratio=median(rat),
                       old_us=median(x["old_us"] for x in group),new_us=median(x["new_us"] for x in group),
                       harmed=int(min(rat)>1.20),gain=int(max(rat)<1/1.10),
                       min_ratio=min(rat),max_ratio=max(rat))
        yield dict(**row,valid=int(ok))


def timing(cases,manifest,checks,nodes,prefixes):
    for r in range(3):
        rec=records("launcher",r,manifest)
        chunks=by(rec,("index",))
        assert len(chunks)==len(cases)==DEPTH
        for p in cases:
            i=p["index"]
            samples=chunks[i,]
            groups=[q for q in samples if q["kind"]=="prefix"]
            if p["control"]:
                orig,=groups
                assert orig["control"]==p["control"]
                prefixes.append(dict(run=r,index=i,n=p["n"],m=p["m"],k=p["k"],control=p["control"],
                                     **{x:orig[x] for x in ("prefix","input","gold")}))
            else:
                assert not groups
            scores=[q for q in samples if q["kind"]=="check"]
            assert scores
            valid=all(s["valid"] for s in scores)
            base=dict(index=i,run=r)
            for s in scores:
                assert set(s["oracle"])==set(arms(p)) and set(s["controls"])==set(arms(p))-{"old"}
                ok=all(not x["wrong"] and x["exact"] for q in ("oracle","controls") for x in s[q].values())
                assert s["valid"]==(ok and s["intact"])
                for a,x in sorted(s["oracle"].items()):
                    chk=s["controls"].get(a)
                    checks.append(dict(**base,arm=a,stage=s["stage"],intact=int(s["intact"]),valid=int(s["valid"]),
                                  indices=x["wrong"],ordered=int(x["raw_exact"]),
                                  same_order=int(chk["raw_exact"]) if chk else None))
            timers=[x for x in samples if x["kind"]=="time"]
            if timers:
                assert sorted(t["phase"] for t in timers)==["direct","graph"]
                assert sorted(c["stage"] for c in scores)==["captured","direct","graph","initial"]
                meta,=[q for q in samples if q["kind"]=="setup"]
                assert set(meta["nodes"])==set(arms(p))
                assert samples[-1]["kind"]=="finish" and samples[-1]["valid"]==valid
                for arm,commands in sorted(meta["nodes"].items()):
                    assert commands and any(v["kind"]==0 for v in commands)
                    for j,q in enumerate(commands):
                        nodes.append(dict(**base,arm=arm,j=j,**q))
            else:
                assert not valid
            for ph in ("direct","graph"):
                z=next((elapsed(t,arms(p)) for t in timers if t["phase"]==ph),None)
                for name in arms(p)[1:]:
                    row=dict(**base,arm=name,phase=ph,valid=int(valid),
                         ordered=int(all(s["controls"][name]["raw_exact"] for s in scores)))
                    if z:
                        control=pair(z["old"],z["aa"])
                        estimates=pair(z["old"],z[name])
                        row.update(**estimates,aa=control["ratio"],
                              stable=int(1/1.05<=control["ratio"]<=1.05 or abs(control["delta"])<2),
                              strict_lo=bound(np.divide(z[name],z["old"]),DEPTH*2*2),
                              old_nodes=len(meta["nodes"]["old"]),new_nodes=len(meta["nodes"][name]),
                              setup_s=meta["elapsed"],bench_s=next(t["wall_s"] for t in timers if t["phase"]==ph))
                        if name not in ("aa","new"):
                            change=pair(z["new"],z[name])
                            row.update(intervention=change["ratio"],ilo=change["lo"],ihi=change["hi"])
                    yield row


def summarize(trials,cases):
    for (i,arm,phase),group in sorted(by(trials,("index","arm","phase")).items()):
        p=cases[i]
        a,b,c=sorted(group,key=lambda x:x["run"])
        assert [x["run"] for x in (a,b,c)]==[0,1,2]
        valid=all(x["valid"] for x in group)
        row={k:p[k] for k in DIMS}
        row.update(phase=phase,arm=arm,valid=int(valid),ordered=int(all(x["ordered"] for x in group)),
                   path=p[arm+"_path"],before=p["old_path"],after=p["new_path"])
        if valid:
            lo,hi=min(b["lo"],c["lo"]),max(b["hi"],c["hi"])
            strict=min(b["strict_lo"],c["strict_lo"])
            row.update(harmed=int(lo>1.20),gain=int(hi<1/1.10),strict_lo=strict,adjusted=int(strict>1.20),
                       harm2=int(lo>1.20 and min(b["delta_lo"],c["delta_lo"])>2),lower=lo,upper=hi,
                       ratio0=a["ratio"],ratio1=b["ratio"],ratio2=c["ratio"],
                       aa=max(abs(x["aa"]-1) for x in (b,c)),stable=min(b["stable"],c["stable"]))
            for key in ("old_us","new_us","ratio","delta"):
                row[key]=median(x[key] for x in group)
            for key in ("old_nodes","new_nodes"):
                row[key]=a[key] if a[key]==b[key]==c[key] else None
            if "intervention" in a:
                row.update(intervention=median(x["intervention"] for x in group),
                           ilo=min(b["ilo"],c["ilo"]),ihi=max(b["ihi"],c["ihi"]))
        yield row


def bridge(cases,summary,perf):
    published={(int(x["index"]),x["phase"]):x for x in read(ROOT/"ggml_cells.csv") if x["pr"]=="28713"}
    assert len(published)==333
    entry={(x["index"],x["phase"],x["arm"]):x for x in summary}
    native={(x["index"],x["mode"]):x for x in perf}
    for p in cases:
        i=p["index"]
        row={k:p[k] for k in DIMS}
        for ph in ("direct","graph"):
            for a in arms(p)[1:]:
                x=entry[i,ph,a]
                for key in ("valid","ratio","harmed","gain","adjusted","harm2","stable"):
                    row[f"{ph}_{a}_{key}"]=x.get(key)
            if (i,ph) in published:
                for k in ("valid","ratio","harmed","gain"):
                    row[f"previous_{ph}_{k}"]=published[i,ph][k]
            new=entry[i,ph,"new"]
            fix="restore" if 513<=p["n"]<=1024 else "sort" if 1025<=p["n"]<=4096 else ("wide" if p["m"]==1 and p["n"]==4097 else None)
            if fix and new.get("harmed"):
                intervention=entry[i,ph,fix]
                row[ph+"_fix"]=fix
                if intervention["valid"]:
                    row[ph+"_reduced"]=int(intervention["ihi"]<1 and intervention["upper"]<=1.2)
        if p["native"]:
            for mode in SETTINGS:
                item=native[i,mode]
                for k in ("valid","ratio","gain","harmed"):
                    row[mode+"_"+k]=item.get(k)
        yield row


def panels(summary,perf):
    for method in ("direct","graph",*SETTINGS):
        if method in SETTINGS:
            values=[q for q in perf if q["mode"]==method]
            fields=("native","added","sampler")
        else:
            values=[q for q in summary if q["arm"]=="new" and q["phase"]==method]
            fields=(*MEMBERS,"native","dev","all")
        for subset in fields:
            batch=[x for x in values if x["added"] or x["sampler"]] if subset=="native" else [
                x for x in values if subset=="all" or x[subset]]
            ok=[q for q in batch if q["valid"]]
            assert batch
            row=dict(method=method,subset=subset,n=len(batch),valid=len(ok),
                     harmed=sum(x["harmed"] for x in ok),gain=sum(x["gain"] for x in ok))
            if len(ok)==len(batch):
                for r in range(3):
                    ratios=[x[f"ratio{r}"] for x in ok]
                    speed=1/geometric_mean(ratios)
                    row[f"speed{r}"]=speed
                    row[f"worst{r}"]=max(ratios)
                    row[f"gate{r}"]=int(speed>=1.1 and max(ratios)<=1.2)
            yield row


def main():
    cases=list(grid())
    for expected,actual in zip(cases,read(HERE/"topk_grid.csv"),strict=True):
        assert {k:str(v) for k,v in expected.items()}=={k:v for k,v in actual.items() if v}
    manifest=compiled()
    tests,raw,calls,pairs=native(manifest,cases)
    perf=list(native_summary(pairs))
    checks,nodes,prefixes=[],[],[]
    trials=list(timing(cases,manifest,checks,nodes,prefixes))
    assert len(prefixes)==108
    for _,group in by(prefixes,("control","run")).items():
        assert sorted(x["n"] for x in group)==[4095,4096,4097]
        assert len({x["input"] for x in group})==3
        assert len({(x["prefix"],x["gold"]) for x in group})==1
    summary=list(summarize(trials,cases))
    outcomes=list(bridge(cases,summary,perf))
    joint=list(panels(summary,perf))
    assert len(outcomes)==DEPTH and len(perf)==126
    for name,items in dict(tests=tests,bench=raw,invocations=calls,timers=pairs,native=perf,
                           checks=checks,layouts=nodes,prefixes=prefixes,runs=trials,summary=summary,bridge=outcomes,
                           gates=joint).items():
        write_csv(ROOT/f"topk_{name}.csv",items)
    print("Native outcomes",len(tests),len(raw),"rows",len(summary),"bad checks",
          sum(not x["valid"] for x in checks))


if __name__=="__main__":
    main()
