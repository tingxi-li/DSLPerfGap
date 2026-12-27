"""Independent clocks, final numerical checks and matched label transport."""
from argparse import ArgumentParser
from collections import Counter
import math
from pathlib import Path
from .build import RESULTS
from .burst_design import EXCLUDED,FAMILY,GROUPS,SCHEDULES,compare_nodes,order,seed,values
from .design import read
from .framework_check import BASE,check_result,sha,signature,validate_manifest
from .framework_design import frame,source_notes
from .framework_report import annotate,collapse,compare,summaries
from .graph_report import ROOT,by
from .stats import data,pair,write_csv


def inspect(c,bag,smoke):
    case,*body,end=bag
    assert case["kind"]=="case" and case["params"]==c
    setup=[z for z in body if z["kind"]=="setup"]
    results=[z for z in body if z["kind"]=="check"]
    tests=[z for z in body if z["kind"]=="time"]
    rec={k:case[k] for k in ("pr","index","run","pos")}
    q=setup[0] if setup else end
    rec.update(prefix=q["input_prefix"],seconds=end["elapsed"],valid=1,error="",ordinary=1,distribution=1,duplicate=1)
    assert end["elapsed"]>0 and len(rec["prefix"])==64
    if setup:
        assert len(setup)==1 and end["kind"]=="finish" and len(tests)==(0 if smoke else len(SCHEDULES))
        assert {z["phase"] for z in tests}==(set() if smoke else set(SCHEDULES))
        assert [r["kind"] for r in body]==["check"]*3+["setup"]+["time","check"]*len(tests)
        assert {z['stage'] for z in results[1:3]}=={"captured1","captured8"}
        assert [r["stage"] for r in results[3:]]==[r["phase"] for r in tests]
        sig=compare_nodes(c,q["short"],q["long"])
        assert sig==q["signatures"]
        rec.update(setup_s=q["elapsed"],**{"trace_"+a:sig[a] for a in BASE},
                   **{"full_"+a:signature(q["short"][a],True) for a in BASE})
    else:
        assert end["kind"]=="invalid" and len(results)<=3 and not tests and end["reason"]==results[-1]["stage"]
    assert results[0]["stage"]=="initial"
    for z in results:
        qual=z["quality"]
        assert set(qual)==set(BASE) and set(z["duplicate_equal"])==set(qual["old"]["checks"])
        valid=check_result(c,qual,q.get("short")) and z["guards"] and z["intact"]
        assert z["valid"]==valid
        if not valid:
            rec.update(valid=0,error=z["stage"])
        if not all(t["conventional"] for t in qual.values()):
            rec["ordinary"]=0
        if not all(t["checks"].get("y",{}).get("distribution",True) for t in qual.values()):
            rec["distribution"]=0
        if not all(z["duplicate_equal"].values()):
            rec["duplicate"]=0
    assert bool(rec["valid"])==bool(end.get("valid"))
    return rec,tests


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
        rec,tests=inspect(c,bag,smoke)
        if not rec["valid"]:
            bad.append([p,j])
        yield c,dict(**rec,group=g),tests
    assert raw[-2]["failures"]==bad


def preflight(folder):
    manifest=validate_manifest(RESULTS)
    for g in GROUPS:
        items=list(load(RESULTS,folder,g,3,manifest,True))
        print(g,len(items),Counter(z["error"] for _,z,_ in items))
        assert all(z["valid"] for _,z,_ in items)

def summarize_time(rec,t):
    phase=t["phase"]
    prep,n=SCHEDULES[phase]
    assert t["prep"]==prep and t["calls"]==n and t["inner"]==1
    assert len(t["order"])==31 and all(sorted(v)==sorted(BASE) for v in t["order"])
    assert set(t["samples"])==set(BASE)
    samples={a:[v/n for v in vals] for a,vals in t["samples"].items()}
    assert all(len(vals)==31 and all(math.isfinite(v) and v>0 for v in vals) for vals in samples.values())
    aa=pair(samples["old"],samples["aa"])
    row=dict(**rec,phase=phase,wall_s=t["wall_s"],calls=n,cost_s=t["wall_s"]+rec["setup_s"],
             aa=aa["ratio"],aa_lo=aa["lo"],aa_us=aa["delta"],
             stable=int(1/1.05<=aa["ratio"]<=1.05 or abs(aa["delta"])<2))
    for a,p in (("old",""),("aa","other_")):
        row.update({p+k:v for k,v in compare(samples[a],samples["new"],FAMILY).items()})
    return row


def original_labels(tables,eligible):
    inputs={}
    phases=("graph","direct")
    sources=read(tables/"framework_inputs.csv")
    for c in sources:
        p,j=int(c["pr"]),int(c["index"])
        if p in eligible:
            assert int(c["valid"])==1
            inputs[c["phase"],p,j]=dict(pr=p,index=j,core=int(c["core"]),dev=int(c["dev"]),valid=1,
                ratio=float(c["ratio"]),**{k:int(c[k]) for k in ("harmed","robust","gain","harm2","screened")})
    assert len(inputs)==2*sum(len(order(g,0)) for g in GROUPS)
    return inputs,phases


def transport(tables,cells,changes):
    fixed=read(tables/"framework_changes.csv")
    eligible={int(x["pr"]) for x in fixed if x["phase"]=="graph" and int(x["complete"])}
    assert len(eligible)==37 and not eligible.intersection(EXCLUDED)
    previous,phases=original_labels(tables,eligible)
    previous.update({(x["phase"],x["pr"],x["index"]):x for x in cells})
    admissions={(x["phase"],x["pr"]):x["primary"] for x in changes}
    for x in fixed:
        admissions[x["phase"],int(x["pr"])]=int(x["primary"])
    for pr in sorted(eligible):
        for phase in (*phases,*SCHEDULES):
            held=[(previous["graph",pr,j],previous[phase,pr,j]) for j in range(1,17)]
            valid=[(a,b) for a,b in held if b["valid"]]
            hit=lambda name:sum(b[name] for _,b in valid)
            pending=[(a,b) for a,b in valid if a["harmed"]]
            gains=[(a,b) for a,b in valid if a["gain"]]
            harmed=hit("harmed")
            same=sum(b["harmed"] for a,b in pending)
            yield dict(phase=phase,pr=pr,primary=admissions["graph",pr],selected=admissions[phase,pr],
                valid=len(valid),original=len(pending),labelled=harmed,matched=same,intersection=int(same>0),
                original_pr=int(bool(pending)),harm=int(harmed>0),gain=hit("gain"),floor=hit("harm2"),
                robust=hit("robust"),floor_pr=int(hit("harm2")>0),robust_pr=int(hit("robust")>0),
                gain_to_loss=sum(b["harmed"] for _,b in gains),
                loss_to_gain=sum(b["gain"] for _,b in pending),
                lost="|".join(str(a["index"]) for a,b in pending if not b["harmed"]),
                kept="|".join(str(a["index"]) for a,b in pending if b["harmed"]),
                added="|".join(str(b["index"]) for a,b in valid if b["harmed"] and not a["harmed"]))


def matched(rows):
    for (phase,),items in sorted(by(rows,("phase",)).items()):
        for subset in ("original","complete"):
            values=items if subset=="complete" else [t for t in items if t["primary"]]
            totals={k:sum(t[k] for t in values) for k in (
                "primary","selected","valid","original","labelled","matched","intersection","original_pr",
                "harm","gain","floor","robust","floor_pr","robust_pr","gain_to_loss","loss_to_gain")}
            yield dict(phase=phase,subset=subset,n=len(values),**totals,
                       retained=int(sum(t["original_pr"] and t["harm"] for t in values)),
                       lost="|".join(str(t["pr"]) for t in values if t["original_pr"] and not t["intersection"]))


def main(root=RESULTS,dest=ROOT):
    build=validate_manifest(root)
    samples={}
    trials=[]
    for group in GROUPS:
        for r in range(3):
            for c,v,times in load(root,root/"burst",group,r,build):
                key=c["pr"],c["index"]
                assert samples.setdefault(key,c)==c
                rec={t["phase"]:t for t in times}
                for phase in SCHEDULES:
                    trials.append(summarize_time(v,rec[phase]) if times else dict(**v,phase=phase))
    assert len(trials)==len(samples)*3*3
    cells=[collapse(samples[p,j],bag) for (phase,p,j),bag in sorted(by(trials,("phase","pr","index")).items())]
    notes={t["pr"]:t for t in source_notes()}
    info=frame()
    changes=[]
    public=[]
    for (phase,pr),rows in sorted(by(cells,("phase","pr")).items()):
        d=info[pr]
        base=dict(pr=pr,project=d["project"],author=d["source_author"],op=rows[0]["op"],kind=notes[pr]["kind"],
                  matched=notes[pr]["matched"],url=d["url"])
        assert rows[0]["dev"] and sum(bool(x["public"]) for x in rows)==base["matched"]
        status,_=annotate(rows,base,"dev")
        changes.append(status)
        if base["matched"]:
            panel,_=annotate(rows,base,"public")
            public.append(panel)
    original=list(transport(dest,cells,changes))
    report=list(matched(original))
    for key,values_ in dict(runs=trials,inputs=cells,changes=changes,public=public,
        summary=list(summaries(changes+public)),transport=original,matched=report).items():
        write_csv(dest/f"burst_{key}.csv",values_)
    for t in report:
        if t["subset"]=="original":
            print(t)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--smoke",type=Path)
    opts=p.parse_args()
    if opts.smoke:
        preflight(opts.smoke)
    else:
        main()
