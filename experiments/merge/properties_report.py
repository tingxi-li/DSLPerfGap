"""Reconstruct the device-query control and its association with the direct event timer."""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
from statistics import median

from .build import RESULTS
from .design import read
from .framework_check import BASE,check_result,sha,signature,validate
from .framework_design import frame,source_notes
from .framework_report import annotate,collapse,compare,summaries
from .fw_variant_load import validate as validate_build
from .graph_report import ROOT,by
from .properties_design import GROUPS,MODES,normalized,order,seed,values
from .stats import data,pair,write_csv


def family(old,new):
    if new==old:
        return "same" if old else "none"
    return "more" if new>old else "fewer"


def inspect(c,bag,smoke):
    case,*body,end=bag
    assert case["kind"]=="case" and case["params"]==c and end["kind"]=="finish" and end["elapsed"]>0
    setup,=[r for r in body if r["kind"]=="setup"]
    short=setup["short"]
    assert setup["signatures"]==validate(c,short)
    assert setup["full"]=={a:signature(short[a],True) for a in BASE}
    measured=setup["measured"]
    assert set(measured)==set(MODES) and all(set(x)==set(BASE) for x in measured.values())
    for a in BASE:
        assert signature(measured["lookup"][a],True)==signature(measured["copy"][a],True)
        assert normalized(measured["lookup"][a])==normalized(short[a])
    count=setup["calls"]
    first=setup["first"]
    assert set(first)==set(BASE) and all(isinstance(n,int) and n>=count[a] for a,n in first.items())
    assert set(count)==set(BASE) and count["aa"]==count["old"]
    assert all(isinstance(n,int) and n>=0 for n in count.values())
    record={k:case[k] for k in ("pr","index","run","pos")}
    record.update(setup_s=setup["elapsed"],prefix=setup["input_prefix"],seconds=end["elapsed"],
                  initial_old=first["old"],initial_new=first["new"],initial_aa=first["aa"],
                  calls_old=count["old"],calls_new=count["new"],change=family(count["old"],count["new"]),
                  valid=1,ordinary=1,distribution=1,duplicate=1,error="",
                  **{"trace_"+a:setup["signatures"][a] for a in BASE},
                  **{"full_"+a:setup["full"][a] for a in BASE})
    checks=[x for x in body if x["kind"]=="check"]
    assert len(checks)>=6 and body[:6]==checks[:6] and body[6]==setup
    assert [u["stage"] for u in checks[:6]]==["direct","graph"]*3
    assert checks[0]["mode"]=="unmodified" and {checks[2]["mode"],checks[4]["mode"]}==set(MODES)
    for i in (0,2,4):
        assert checks[i]["mode"]==checks[i+1]["mode"]
    for z in checks:
        q=z["quality"]
        assert set(q)==set(BASE) and set(z["duplicate_equal"])==set(q["old"]["checks"])
        valid=check_result(c,q,short) and z["guards"] and z["intact"]
        assert valid==z["valid"]
        if not valid:
            record.update(valid=0,error=z["stage"])
        if not all(v["conventional"] for v in q.values()):
            record["ordinary"]=0
        if not all(v["checks"].get("y",{}).get("distribution",True) for v in q.values()):
            record["distribution"]=0
        if not all(z["duplicate_equal"].values()):
            record["duplicate"]=0
    assert record["valid"]==end["valid"]
    if smoke or not all(t["valid"] for t in checks[:6]):
        assert len(body)==7 and len(checks)==6
        return record,None
    assert len(checks)==9 and body[8:]==checks[6:] and body[7]["kind"]=="time"
    assert [t["stage"] for t in checks[6:]]==["terminal","after","after"]
    assert checks[6]["mode"]=="both" and {t["mode"] for t in checks[7:]}==set(MODES)
    return record,body[7]


def load(root,folder,g,r,build,smoke=False):
    raw=data(folder/f"{g}-{r}.jsonl.gz")
    env,head=raw[:2]
    assert env["seed"]==seed(g,r)
    assert head["kind"]=="change" and head["builds"]==build and head["cudnn"]>0
    assert head["run"]==r and head["group"]==g and head["smoke"]==smoke
    assert head["build_sha256"]==sha((root/"framework_builds.csv").read_bytes())
    schedule=order(g,r)
    assert raw[-2]["kind"]=="complete" and raw[-2]["count"]==len(schedule)
    bad=[]
    for i,(c,bag) in enumerate(zip(schedule,by(raw[2:-2],("pr","index")).values(),strict=True)):
        p,j=c["pr"],c["index"]
        assert all(v["pos"]==i and v["pr"]==p and v["index"]==j and v["run"]==r for v in bag)
        assert bag[0]["input_seed"]==values(c,r)
        rec,t=inspect(c,bag,smoke)
        if not rec["valid"]:
            bad.append([p,j])
        yield c,dict(**rec,group=g),t
    assert raw[-2]["failures"]==bad


def preflight(folder):
    build=validate_build("properties")
    for g in GROUPS:
        items=list(load(RESULTS,folder,g,3,build,True))
        print(g,len(items),Counter(z["change"] for _,z,_ in items),Counter(z["error"] for _,z,_ in items))
        assert all(z["valid"] for _,z,_ in items)


# Exploratory simultaneous check. 900 possible inputs, 2 confirmations,
# 2 reference arms, 3 contrasts and 3 one-sided endpoints each.
FAMILY=900*2*2*3*3


def reduce_time(rec,t):
    assert t["phase"]=="direct" and t["prep"]=="evict" and t["inner"]==1
    names=[m+"_"+a for m in MODES for a in BASE]
    assert set(t["samples"])==set(names)
    assert len(t["order"])==31 and all(sorted(row)==sorted(names) for row in t["order"])
    assert all(len(t["samples"][k])==31 for k in names)
    compare_mode={}
    for arm in ("old","new"):
        k=compare(t["samples"]["copy_"+arm],t["samples"]["lookup_"+arm],FAMILY)
        compare_mode.update({arm+"_query_"+j:k[j] for j in ("ratio","lo","hi","delta","delta_lo","delta_hi","strict_lo","strict_delta")})
    for m in MODES:
        ts={a:t["samples"][m+"_"+a] for a in BASE}
        aa=pair(ts["old"],ts["aa"])
        yield dict(**rec,**compare_mode,phase=m,wall_s=t["wall_s"],cost_s=t["wall_s"]+rec["setup_s"],
                   aa=aa["ratio"],aa_lo=aa["lo"],aa_us=aa["delta"],
                   stable=int(1/1.05<=aa["ratio"]<=1.05 or abs(aa["delta"])<2),
                   **compare(ts["old"],ts["new"],FAMILY),
                   **{"other_"+k:v for k,v in compare(ts["aa"],ts["new"],FAMILY).items()})


def combine(c,g):
    row=collapse(c,g)
    for key in ("calls_old","calls_new","change"):
        z,={v[key] for v in g}
        row[key]=z
    if row["valid"]:
        later=[t for t in g if t["run"]]
        for arm in ("old","new"):
            prefix=arm+"_query_"
            row[prefix+"ratio"]=median(t[prefix+"ratio"] for t in g)
            row[prefix+"delta"]=median(t[prefix+"delta"] for t in g)
            for endpoint,f in (("lo",min),("hi",max),("delta_lo",min),("delta_hi",max),("strict_lo",min),("strict_delta",min)):
                row[prefix+endpoint]=f(t[prefix+endpoint] for t in later)
    return row


def crosswalk(cells,dest):
    baseline={(x["phase"],int(x["pr"]),int(x["index"])):x for x in read(dest/"framework_inputs.csv")}
    for (p,i),bag in sorted(by(cells,("pr","index")).items()):
        x={v["phase"]:v for v in bag}
        for mode in ("graph","direct"):
            x[mode]=baseline[mode,p,i]
        u=x["lookup"]
        keep=("pr","index","op","core","dev","public","calls_old","calls_new","change")
        out={k:u[k] for k in keep}
        out["valid"]=int(all(int(z["valid"]) for z in x.values()))
        if out["valid"]:
            for mode in ("graph","direct","lookup","copy"):
                z=x[mode]
                assert z["old_path"]==u["old_path"] and z["new_path"]==u["new_path"]
                for k in ("ratio","old_us","new_us","delta","lower","upper"):
                    out[mode+"_"+k]=float(z[k])
                for k in ("harmed","gain","stable","robust"):
                    out[mode+"_"+k]=int(z[k])
            for a in ("old","new"):
                out.update({k:v for k,v in u.items() if k.startswith(a+"_query_")})
        yield out


def escapes(cases,cells):
    chosen={(t["pr"],t["index"],t["phase"]):t for t in cells}
    for t in cases:
        if not t["valid"]:
            continue
        x=chosen[t["pr"],t["index"],"lookup"]
        y=chosen[t["pr"],t["index"],"copy"]
        row={k:t[k] for k in ("pr","index","op","core","dev","change","graph_harmed","lookup_harmed","copy_harmed")}
        stable=x["stable"] and y["stable"]
        for tag,lo,hi,gap in (("","lower","upper","delta_lo"),("strict_","strict_lo","strict_hi","strict_delta")):
            lower=min(x[ref+lo] for ref in ("","other_"))
            upper=max(y[ref+hi] for ref in ("","other_"))
            qlo=x["new_query_"+tag+"lo"]
            delta=x["new_query_"+gap]
            resolved=stable and lower>1.2 and upper<1.2 and qlo>1.1 and delta>2
            row.update({tag+k:v for k,v in dict(lookup_lower=lower,copy_upper=upper,query_lower=qlo,
                                                 delta_lower=delta,resolved=int(resolved)).items()})
        row.update(stable=int(stable),absent=int(x["harmed"] and not y["harmed"]))
        yield row


def totals(items):
    groups=by(items,("change",))
    for (change,),bag in [(("all",),items),*sorted(groups.items())]:
        pool=[q for q in bag if q["valid"]]
        if not pool:
            continue
        held=[q for q in pool if q["core"] and not q["dev"]]
        for label,data_ in (("all",pool),("held",held)):
            if not data_:
                continue
            z=dict(change=change,subset=label,n=len(data_),prs=len({q["pr"] for q in data_}))
            for phase in ("graph","direct","lookup","copy"):
                slow=[t for t in data_ if t[phase+"_harmed"]]
                z.update({phase+"_harm":len(slow),phase+"_harm_pr":len({v["pr"] for v in slow}),
                          phase+"_also":sum(q["graph_harmed"] for q in slow),
                          phase+"_gain":sum(t[phase+"_gain"] for t in data_),
                          phase+"_ratio":median(t[phase+"_ratio"] for t in data_)})
            for a in ("old","new"):
                z[a+"_delta"]=median(t[a+"_query_delta"] for t in data_)
            for f in ("direct","lookup"):
                z[f+"_lost"]=sum(t[f+"_harmed"] and not t["copy_harmed"] for t in data_)
            yield z


def report(root=RESULTS,dest=ROOT):
    build=validate_build("properties",root)
    samples={}
    trials=[]
    for g in GROUPS:
        for r in range(3):
            for c,rec,t in load(root,root/"properties",g,r,build):
                assert samples.setdefault((c["pr"],c["index"]),c)==c
                trials.extend(reduce_time(rec,t) if t else [dict(**rec,phase=k) for k in MODES])
    assert len(trials)==6*len(samples)
    cells=[combine(samples[p,j],bag) for (m,p,j),bag in sorted(by(trials,("phase","pr","index")).items())]
    notes={t["pr"]:t for t in source_notes()}
    registry=frame()
    changes=[]
    for (_,pr),items in sorted(by(cells,("phase","pr")).items()):
        d=registry[pr]
        base=dict(pr=pr,project=d["project"],author=d["source_author"],op=items[0]["op"],kind=notes[pr]["kind"],
                  matched=notes[pr]["matched"],url=d["url"])
        for what in (("dev","public") if base["matched"] else ("dev",)):
            x,_=annotate(items,base,what)
            changes.append(x)
    comparisons=list(crosswalk(cells,dest))
    groups=list(totals(comparisons))
    for name,vals in dict(runs=trials,inputs=cells,changes=changes,summary=list(summaries(changes)),
                         controls=comparisons,groups=groups,escapes=list(escapes(comparisons,cells))).items():
        write_csv(dest/f"properties_{name}.csv",vals)
    for x in groups:
        if x["subset"]=="held":
            print(x)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--smoke",type=Path)
    a=p.parse_args()
    if a.smoke:
        preflight(a.smoke)
    else:
        report()
