"""Offline checks of row-level perturbations and model-level replication."""
from statistics import median
import json

from .build import RESULTS
from .design import read
from .graph_report import ROOT,by,extract,process,checks_table,confirm
from .pivot_design import cases,MODELS,slots,iteration_count,verify_groups
from .scope_report import single
from .stats import data,pair,write_csv

PAIRS=(("old","new"),("easy_old","easy_new"),("easy_old","old"),("easy_new","new"),
       ("old","aa"),("easy_old","easy_aa"))
ATTRS=("index","vocab","batch","level","which","p","prep","base","arm")


def logs(root,model,r):
    raw=data(root/"pivot"/f"{model}-{r}.jsonl.gz")
    header=raw[1]
    assert not header["smoke"] and header["pr"]==2752 and header["run"]==r and header["model"]==model
    assert header["probe"]==read(root/"pivot_build.csv")[0]["binary"]
    assert header["binaries"]=={s["arm"]:s["binary"] for s in read(root/"air_builds.csv")}
    return raw


def grid(raw,r,checks,diagnostics,smoke=False):
    groups=by([x for x in raw if x["kind"] in ("time","iterations","check")],("index",))
    plan=list(cases())
    if not smoke:
        assert len(groups)==len(plan)==52
    for (j,),rows in groups.items():
        spec=plan[j]
        assert all(t[k]==v for t in rows for k,v in spec.items())
        label=dict(run=r,index=j,**spec)
        b=spec["batch"]
        seen={}
        rounds={}
        samples={}
        for x in rows:
            if x["kind"]=="iterations":
                name=x["arm"]
                assert name in ("old","easy_old") and name not in rounds
                actual=x["observed"]
                expected=x["expected"]
                assert len(actual)==len(expected)==b and min(actual)>=1
                changed=b if spec["which"]=="all" else 1
                predicted=iteration_count(spec["level"]) if name=="old" else 2
                assert sorted(expected)==[2]*(b-changed)+[predicted]*changed
                rounds[name]=max(actual)
                diagnostics.append(dict(**label,arm=name,exact=int(x["exact"]),
                    match=int(actual==expected),minimum=min(actual),median=median(actual),
                    maximum=max(actual),predicted=predicted,differ=sum(a!=2 for a in actual)))
            elif x["kind"]=="check":
                arm=x["arm"]
                assert arm not in seen
                ok=x["valid"]
                assert ok==(x["anchor"]["passed"] and x["pair"]["passed"])
                seen[arm]=int(ok)
                checks.append(dict(**label,arm=arm,valid=int(ok),reference_exact=int(x["anchor"]["exact"]),
                              exact=int(x["pair"]["exact"]),equal_to_easy=int(x["exact_between_inputs"]),
                              max_abs=x["anchor"]["max_abs"],support=x["anchor"].get("support_xor")))
            else:
                assert x["prep"] not in samples
                samples[x["prep"]]=x
        assert set(rounds)==({"old","easy_old"} if spec["p"]<1 else set())
        assert set(samples)=={"evict","repeat"}
        assert set(seen)=={u for p in PAIRS for u in p}
        for mode,x in samples.items():
            s=x["samples"]
            assert x["inner"]==1 and set(s)==set(seen)
            assert len(x["order"])==31 and all(len(d)==31 for d in s.values())
            assert all(sorted(o)==sorted(s) for o in x["order"])
            results={(a,b):pair(s[a],s[b]) for a,b in PAIRS}
            control=[results[t] for t in PAIRS[-2:]]
            aa=int(all(1/1.05<=c["ratio"]<=1.05 or abs(c["delta"])<2 for c in control))
            for (a,b),val in results.items():
                yield dict(**label,prep=mode,base=a,arm=b,valid=seen[a]*seen[b],
                           all_valid=min(seen.values()),stable=aa,rounds=rounds.get("old"),**val)


def pivot_summary(records):
    for name,rows in by(records,ATTRS).items():
        a,b,c=sorted(rows,key=lambda x:x["run"])
        assert [x["run"] for x in (a,b,c)]==[0,1,2]
        row=dict(zip(ATTRS,name))
        row.update(valid=min(b["valid"],c["valid"]),all_valid=min(b["all_valid"],c["all_valid"]),
                   stable=min(b["stable"],c["stable"]),rounds=b["rounds"],
                   lower=min(b["lo"],c["lo"]),upper=max(b["hi"],c["hi"]))
        for j,d in enumerate((a,b,c)):
            for k in ("old_us","new_us","ratio","delta","lo","hi","rounds"):
                row[k+str(j)]=d[k]
        for k in ("old_us","new_us","ratio","delta"):
            row[k]=(b[k]+c[k])/2
        row.update(harm=int(row["valid"] and row["lower"]>1.2),
                   gain=int(row["valid"] and row["upper"]<1/1.1))
        yield row


def papers(raw,name,r,smoke=False):
    header,=[x for x in raw if x["kind"]=="cases"]
    assert header["windows"]==json.loads(json.dumps(list(slots(name,r))))
    groups=by([x for x in raw if x["kind"]=="iterations"],("batch","p","request"))
    if not smoke:
        assert len(groups)==4*2*6
    meta={(x["batch"],x["request"]):x for x in raw if x["kind"]=="replay"}
    for (batch,p,j),(x,) in groups.items():
        assert len(x["observed"])==batch and p<1 and min(x["observed"])>0
        values=x["observed"]
        z=meta[batch,j]
        yield dict(model=name,run=r,request=j,batch=batch,p=p,minimum=min(values),
                   median=median(values),maximum=max(values),exact=int(x["exact"]),
                   entropy=z["mean_entropy"],peak=z["mean_top1"])


def comparison(table,base):
    def key(r):
        return r["model"],int(r["batch"]),float(r["p"]),r["phase"]
    common={key(x):x for x in base if x["arm"]=="new"}
    seen=set()
    for y in table:
        if y["arm"]!="new":
            continue
        k=key(y)
        assert k not in seen
        seen.add(k)
        x=common[k]
        row=dict(zip(("model","batch","p","phase"),k))
        for corpus,z in (("gov",x),("qasper",y)):
            for col in ("valid","valid_screen","stable_aa","exact","old_us","new_us","delta",
                        "ratio","ratio0","ratio1","ratio2","lower","upper","material","harm20","gain10"):
                row[corpus+"_"+col]=z[col]
        row["both_valid"]=int(int(x["valid"]) and y["valid"])
        row["gap_pp"]=100*(y["ratio"]-float(x["ratio"]))
        yield row
    assert len(seen)==72 and seen==set(common)


def main(root=RESULTS,dest=ROOT):
    verify_groups()
    checks,diag=[],[]
    rows=[x for r in range(3) for x in grid(logs(root,"grid",r),r,checks,diag)]
    summary=list(pivot_summary(rows))
    assert len(summary)==52*2*len(PAIRS)
    for suffix,values in (("checks",checks),("iterations",diag),("runs",rows),("summary",summary)):
        write_csv(dest/("pivot_"+suffix+".csv"),values)
    print("Pivots",len(rows),"contrasts, predictions missed",sum(not x["match"] for x in diag),
          "probe differences",sum(not x["exact"] for x in diag),
          "checks failed",sum(not x["valid"] for x in checks))
    reqs,scores,traces,iterations=[],[],[],[]
    for name in MODELS:
        for r in range(3):
            raw=logs(root,name,r)
            iterations.extend(papers(raw,name,r))
            extract("air_model",raw,reqs,scores,traces)
    runs=list(process(reqs,"air_model"))
    table=list(confirm(runs,"air_model"))
    results=dict(requests=reqs,runs=runs,checks=list(checks_table(scores,"air_model")),summary=table,
                 iterations=iterations,pairing=list(comparison(table,read(dest/"air_model_summary.csv"))),
                 projection=single({"summary":table},"air_model")["air_model_projection"])
    for key,items in results.items():
        if key in ("requests","runs","checks","summary"):
            for row in items:
                row["study"]="qasper"
        write_csv(dest/("qasper_"+key+".csv"),items)
    print("Qasper",len(table),"contrasts,",sum(not x["valid"] for x in scores),"checks failed,",
          sum(not x["exact"] for x in iterations),"probe differences")


if __name__=="__main__":
    main()
