"""Quantify selection cost in the same and different execution contexts, without refitting."""
from math import exp,fsum,log
from statistics import median
from .audit import source
from .build import RESULTS
from .graph_report import ROOT,by
from .greedy_plan import (KEYS,PR,PHASES,MODEL,MARGINS,forecast,status,plan)
from .greedy_suite import check
from .light_decisions import measure
from .light_design import PUBLIC
from .light_frame import read
from .stats import data,flatten_hw,write_csv,lower_rank

CORE=("model","context","batch")
assert lower_rank(31,len(PHASES)*30*16)==4
LABELS=("loss","gain","bounded")
METHODS=("unchanged","relative","published","cold","tail")


def published():
    sample=[x for x in read(PUBLIC) if int(x["pr"])==PR]
    assert len(sample)==3
    return exp(fsum(log(float(x["before_us"])/float(x["after_us"])) for x in sample)/len(sample))


def records(root):
    clips=[]
    observed=[]
    coverage=[]
    for r in (3,0,1,2):
        for key in KEYS:
            location=root.parent/"attempts/greedy_preflight" if r==3 else root/"greedy"
            failed=check(location,key,r)
            raw=data(location/f"{key}-{r}.jsonl.gz")
            env=raw[0]
            assert all(source(n,h) for n,h in env["digest"].items())
            assert r!=3 or not failed
            telemetry=list(flatten_hw(raw))
            coverage.append(dict(model=key,run=r,invalid=len(failed),smoke=int(r==3),
                                 gpu=env["gpu"],cuda=env["cuda"],torch=env["packages"]["torch"],
                                 triton=env["packages"]["triton"],duration=raw[-1]["s"],
                                 sm_min=min(x["sm"] for x in telemetry),sm_max=max(x["sm"] for x in telemetry),
                                 mem_min=min(x["mem"] for x in telemetry),mem_max=max(x["mem"] for x in telemetry),
                                 other=max(x["other"] for x in telemetry),peak=raw[-1]["allocated"]))
            groups=by(raw[2:-2],("pos",))
            for j,c in enumerate(plan(key,r)):
                rows=groups[j,]
                initial=rows[0]
                finish=rows[-1]
                checks=[x for x in rows if x["kind"]=="check"]
                timings=[x for x in rows if x["kind"]=="time"]
                info=dict(**c,run=r,pos=j,valid=int(finish["valid"]))
                sha=initial["hashes"]["0"]
                checks_=[*initial["checks"].values(),*[v for x in checks for v in x["tests"].values()]]
                meta=dict(**info,elapsed=finish["seconds"],synthetic=initial["synthetic"],
                          ids=sha["ids"],logits=sha["logits"],cache=sha["cache"],predicted_ids=initial["token_ids"],
                          compared=len(checks_),agreement=sum(x["ids"] for x in checks_),
                          largest_logprob_error=max(x["logprob_error"] for x in checks_))
                if info["valid"]:
                    setup,=[x for x in rows if x["kind"]=="setup"]
                    meta.update(producer=setup["producer"],nodes=setup["producer_nodes"],
                                old_launches=sum(x["kind"]==0 for x in setup["arms"]["old"]["kernels"]),
                                new_launches=sum(x["kind"]==0 for x in setup["arms"]["new"]["kernels"]))
                clips.append(meta)
                if r==3:
                    continue
                for phase in PHASES:
                    record=dict(**info,phase=phase)
                    if info["valid"]:
                        t,=[x for x in timings if x["phase"]==phase]
                        record.update(**measure(t),wall=t["wall_s"])
                    observed.append(record)
    assert len(clips)==120 and len(observed)==630 and len(coverage)==20
    for _,g in by(clips,["model","run","batch"]).items():
        assert len(g)==2 and g[0]["synthetic"]==g[1]["synthetic"] and g[0]["ids"]==g[1]["ids"]
    return coverage,clips,observed


def classify(rows):
    first,second,last=sorted(rows,key=lambda z:z["run"])
    assert [first["run"],second["run"],last["run"]]==[0,1,2]
    model=first["phase"] in MODEL
    out={k:first[k] for k in (*CORE,"phase","vocab","prefix","prompt")}
    if not all(x["valid"] for x in rows):
        return dict(**out,valid=0,stable=0,label="invalid",joint_label="invalid")
    dup=max(abs(x["control_ratio"]-1) for x in (second,last))
    stable=(dup<.01 if model else all(x["stable"] for x in (second,last)))
    out.update(valid=1,stable=int(stable),aa_deviation=100*dup,screen=first["old_ratio"],
               ratio1=second["old_ratio"],ratio2=last["old_ratio"])
    for metric in ("ratio","before","after","delta"):
        out[metric]=median(x["old_"+metric] for x in (second,last))
    out["pct"]=100*(out["ratio"]-1)
    refs=("old_","aa_")
    for prefix,low,high in (("","lo","hi"),("joint_","low","high")):
        a=min(x[t+low] for x in (second,last) for t in refs)
        b=max(x[t+high] for x in (second,last) for t in refs)
        slow=min(x[t+"d"+low] for x in (second,last) for t in refs)
        fast=max(x[t+"d"+high] for x in (second,last) for t in refs)
        result=dict(lo=a,hi=b,dlo=slow,dhi=fast,label=status(a,b,stable,1 if model else None))
        if model:
            for m in MARGINS:
                result["margin"+str(m)]=status(a,b,stable,m)
        out.update({prefix+k:v for k,v in result.items()})
    return out


def matched(cells,measurements):
    screens={tuple(t[k] for k in (*CORE,"phase")):t for t in measurements if t["run"]==0}
    speed=published()
    for key,group in sorted(by(cells,CORE).items()):
        x={t["phase"]:t for t in group}
        assert len(x)==len(group)==len(PHASES)
        valid=all(t["valid"] for t in group)
        row=dict(zip(CORE,key,strict=True))
        row.update(valid=int(valid),vocab=group[0]["vocab"],printed=speed)
        for name,t in x.items():
            for f in ("pct","delta","before","after","lo","hi","label","joint_label","aa_deviation"):
                row[name+"_"+f]=t.get(f,"")
        if valid:
            full=x["full"]
            cold=x["cold"]
            tail=x["tail"]
            estimates=forecast(*(screens[key+(s,)] for s in ("full","cold","tail")),speed)
            row.update({name+"_pred":value for name,value in estimates.items()})
            row.update({name+"_error":abs(value-full["pct"]) for name,value in estimates.items()})
            row.update(cold_share_pct=100*cold["before"]/full["before"],
                       tail_share_pct=100*tail["before"]/full["before"],
                       synthetic_to_real=x["cold"]["delta"]-x["synthetic"]["delta"],
                       after_producer=tail["delta"]-cold["delta"],full_minus_tail=full["delta"]-tail["delta"],
                       full_minus_cold=full["delta"]-cold["delta"],
                       split_minus_full=x["split"]["delta"]-full["delta"])
            for m in MARGINS:
                row["outcome"+str(m)]=full["margin"+str(m)]
                row["joint"+str(m)]=full["joint_margin"+str(m)]
        yield row


def predict(items):
    for x in items:
        if not x["valid"]:
            continue
        for method in METHODS:
            predicted=x[method+"_pred"]
            for m in MARGINS:
                label=status(1+predicted/100,1+predicted/100,True,m)
                if label=="unresolved":
                    label="bounded"   # a point estimate equal to either threshold does not trip it
                actual=x["outcome"+str(m)]
                joint=x["joint"+str(m)]
                row={k:x[k] for k in CORE}
                row.update(method=method,margin=m,estimate=predicted,measured=x["full_pct"],
                           error=predicted-x["full_pct"],absolute=x[method+"_error"],forecast=label,
                           actual=actual,clear=int(actual in LABELS),joint=joint,joint_clear=int(joint in LABELS))
                yield row


def aggregate(predictions):
    for dims,rows in sorted(by(predictions,("method","margin")).items()):
        for context in ("all","prefill","decode"):
            group=[t for t in rows if context=="all" or t["context"]==context]
            if not group:
                continue
            for field in ("actual","joint"):
                paired=[t for t in group if t[field] in LABELS]
                out=dict(method=dims[0],margin=dims[1],context=context,evidence=field,
                         settings=len(group),clear=len(paired),inconclusive=len(group)-len(paired),
                         correct=sum(t[field]==t["forecast"] for t in paired),
                         median_abs=median(t["absolute"] for t in group),
                         mean_abs=fsum(t["absolute"] for t in group)/len(group),
                         median_signed=median(t["error"] for t in group),
                         max_abs=max(t["absolute"] for t in group))
                for i in LABELS:
                    for j in LABELS:
                        out[i+"_as_"+j]=sum((t[field],t["forecast"])==(i,j) for t in paired)
                assert sum(out[i+"_as_"+j] for i in LABELS for j in LABELS)==out["clear"]
                yield out


def analyze(observed):
    cells=[classify(v) for k,v in sorted(by(observed,(*CORE,"phase")).items())]
    pairs=list(matched(cells,observed))
    pred=list(predict(pairs))
    return dict(cells=cells,matches=pairs,predictions=pred,overview=list(aggregate(pred)))


def main(root=RESULTS,dest=ROOT):
    coverage,batches,measures=records(root)
    result=dict(coverage=coverage,inputs=batches,process=measures,**analyze(measures))
    for name,table in result.items():
        assert table,name
        write_csv(dest/f"greedy_{name}.csv",table)
    for row in result["overview"]:
        if row["evidence"]=="actual" and row["context"]=="all" and row["margin"]==1:
            print(row["method"],row["correct"],"/",row["clear"],"median absolute pp",row["median_abs"])


if __name__=="__main__":
    main()
