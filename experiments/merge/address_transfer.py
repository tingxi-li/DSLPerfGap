"""K2f. Freeze forecasts using a disjoint group of earlier model definitions."""
from collections import Counter
from math import isclose, prod
from statistics import mean, median

from .build import HERE, RESULTS
from .design import read
from .family_frame import selected
from .graph_report import by, ROOT
from .stats import data, write_csv

SCALE=("calls","rows","elements")
PHASE=("single","steady")
RULES=("zero","first","largest",*SCALE)
CLASSIFY=(*RULES,"any")


def amount(q):
    shape=q["shape"]
    assert shape and min(shape)>0 and shape[-1]%4==0
    offset=q.get("postmod",q.get("xmod"))
    if not q["contiguous"]:
        assert q.get("postmod",0)==0
        offset=0
    assert offset==0, "Activation already unaligned on entry to historical kernel"
    return (1,prod(shape[:-1]),prod(shape)) if q["wmod"] or q["bmod"] else (0,0,0)


def counts(calls):
    z=[amount(x) for x in calls]
    largest=max(range(len(calls)),key=lambda j:prod(calls[j]["shape"]))
    return dict(zip(SCALE,map(sum,zip(*z,strict=True)),strict=True),first=z[0][-1]*len(z),
                largest=z[largest][-1]*len(z),total=len(z),widest=largest,
                active_max=max(v[-1] for v in z))


def calibrate(root,dest):
    index={(q["model"],int(q["batch"]),int(q["slot"]),q["phase"]):q
           for q in read(dest/"flat_local_runs.csv") if q["layout"]=="packed"
           and q["run"]=="0" and q["dtype"]=="fp32"}
    valid={(q["model"],int(q["batch"]),int(q["slot"])):q
           for q in read(dest/"flat_signatures.csv") if q["layout"]=="packed"
           and q["run"]=="0" and q["dtype"]=="fp32"}
    assert all(q["valid"]=="1" for q in valid.values())
    for tag in read(HERE/"flat_models.csv"):
        model=tag["model"]
        base=data(root/"flat"/(model+"-0.jsonl.gz"))
        for u in base:
            if u["kind"]!="case" or u["layout"]!="packed" or u["dtype"]!="fp32":
                continue
            features=u["plan"]["sites"]
            geo=counts(features)
            batch=u["batch"]
            observed={(q["slot"],amount(q)) for q in features}
            frequencies=Counter(q["slot"] for q in features)
            assert len(observed)==len(frequencies) and geo["calls"]==int(tag["exposed"])
            assert all(frequencies[i]==int(valid[model,batch,i]["frequency"]) for i in frequencies)
            assert all((v[0]>0)==(valid[model,batch,i]["path"]=="two") for i,v in observed)
            keys=[i for i,v in sorted(observed) if v[0]]
            total=sum(float(valid[model,batch,i]["seconds"]) for i in sorted(frequencies))
            charged=sum(float(valid[model,batch,i]["seconds"]) for i in keys)
            for phase in PHASE:
                value=sum(float(index[model,batch,i,phase]["delta"])*frequencies[i] for i in keys)
                yield dict(model=model,family=tag["family"],batch=batch,phase=phase,**geo,us=value,
                           slots=len(keys),all_slots=len(frequencies),source_s=charged,all_s=total)


def rates(training):
    for ph in PHASE:
        base=[q for q in training if q["phase"]==ph]
        assert len(base)==12
        total={k:sum(v[k] for v in base) for k in (*SCALE,"us","source_s","all_s","slots","all_slots")}
        yield dict(phase=ph,**total,**{k+"_rate":total["us"]/total[k] for k in SCALE})


def features(root,seen):
    for model,v in selected().items():
        raw=data(root/"family"/(model+"-0.jsonl.gz"))
        for batch in (1,16):
            traces,=[q for q in raw if q["kind"]=="traces" and q["batch"]==batch]
            old=[q["samples"]["p_old"] for q in raw if q["kind"]=="time" and q["batch"]==batch]
            assert len(old)==7 and all(len(x)==21 and min(x)>0 for x in old)
            baseline=median(median(s) for s in old)
            geo=counts(traces["plan"]["packed"])
            assert geo["calls"]==int(v["exposed"])
            yield dict(model=model,arch=v["arch"],family=v["family"],held_class=int(v["family"] not in seen),
                       positive=int(v["positive"]),batch=batch,**geo,old0=baseline)


def predict(rate,target):
    for kind in CLASSIFY:
        row=dict(**target,phase=rate["phase"],method=kind)
        if kind!="any":
            if kind=="zero":
                us=0.
            else:
                key=kind if kind in SCALE else "elements"
                us=rate[key+"_rate"]*target[kind]
            row.update(predicted_us=us,predicted=100*us/target["old0"])
        for j in (1,2,5):
            row["warn"+str(j)]=int(target["calls"]>0 if kind=="any" else row["predicted"]>j)
        yield row


def predictions(root,dest):
    source=list(calibrate(root,dest))
    table=list(rates(source))
    targets=list(features(root,{u["family"] for u in source}))
    assert len(targets)==42 and not {u["model"] for u in targets}&{q["model"] for q in source}
    rows=[t for u in table for v in targets for t in predict(u,v)]
    return dict(source=source,rates=table,targets=targets,predictions=rows)


def outcome(t,base,interaction):
    assert int(base["measured"])==t["calls"] and int(base["total"])==t["total"]
    assert t["arch"]==base["arch"] and int(base["positive"])==t["positive"]
    assert isclose(t["old0"],float(base["old_us0"]),rel_tol=1e-12)
    v=dict(**t,valid=int(base["valid"]),stable=int(base["stable"]),
           actual=100*(float(base["ratio"])-1),observed_us=float(base["delta"]),
           low=100*(float(base["ratio_lower"])-1),high=100*(float(base["ratio_upper"])-1),
           interaction_us=float(interaction["delta"]),
           comparable=int(base["stable"]==base["valid"]=="1"),
           paired=int(interaction["stable"]==interaction["valid"]=="1"))
    if "predicted" in t:
        if v["comparable"]:
            v.update(error=t["predicted"]-v["actual"],absolute=abs(t["predicted"]-v["actual"]))
        if v["paired"]:
            v["paired_error"]=abs(t["predicted_us"]-v["interaction_us"])
    for size in ("1","2","5"):
        state=base["direction"+("" if size=="1" else size)]
        if state in ("inside","slower","faster"):
            flag=t["warn"+size]
            assert v["comparable"]
            cell=("hit" if flag else "miss") if state=="slower" else ("unsupported" if flag else "clear")
        else:
            assert state in ("ineligible","unstable","unresolved")
            cell=state
        v["outcome"+size]=state
        v["decision"+size]=cell
    return v


def evaluate(dest,forecast):
    def keyed(group,fields):
        pairs=[((t["model"],int(t["batch"])),t) for t in read(dest/("family_"+group+".csv"))
               if all(t[k]==x for k,x in fields.items())]
        assert len(dict(pairs))==len(pairs)==42
        return dict(pairs)
    main=keyed("models",dict(base="p_old",arm="p_new"))
    paired=keyed("contrasts",dict(contrast="pr"))
    for t in forecast:
        k=t["model"],t["batch"]
        yield outcome(t,main[k],paired[k])


def strata(table):
    for exposure,flag in (("positive",1),("control",0),("all",None)):
        for batch in (0,1,16):
            for general in (0,1):
                subset=[v for v in table if (flag is None or v["positive"]==flag)
                        and (batch==0 or v["batch"]==batch) and (not general or v["held_class"])]
                assert subset
                yield dict(exposure=exposure,batch=batch,novel=general),subset


def collapse(rows):
    index=by(rows,("method",))
    assert set(index)=={(k,) for k in CLASSIFY}
    ref=index["elements",]
    classes={}
    for k,g in by(ref,("family",)).items():
        values=[v["absolute"] for v in g if v["comparable"]]
        if values:
            classes[k]=mean(values)
    for (method,),g in sorted(index.items()):
        assert len(g)==len(ref) and all((v["model"],v["batch"])==(w["model"],w["batch"]) for v,w in zip(g,ref))
        valid=[z for z in g if z["comparable"]]
        pairs=[z for z in g if z["paired"]]
        rec=dict(method=method,total=len(g),comparable=len(valid),pairs=len(pairs),classes=len(classes))
        if method!="any":
            if pairs:
                rec["paired_mae_us"]=mean(q["paired_error"] for q in pairs)
            if valid:
                scores=[q["absolute"] for q in valid]
                worst=max(valid,key=lambda x:x["absolute"])
                rec.update(mae=mean(scores),bias=mean(q["error"] for q in valid),
                           med=median(scores),maximum=max(scores),worst=worst["model"],worst_batch=worst["batch"])
                counts=Counter()
                for family,group in by(valid,("family",)).items():
                    value=mean(z["absolute"] for z in group)
                    compare=classes[family]
                    side="tie" if isclose(value,compare,abs_tol=1e-12,rel_tol=1e-12) else (
                        "lower" if value<compare else "higher")
                    counts[side]+=1
                assert sum(counts.values())==len(classes)
                rec.update({k:counts[k] for k in ("lower","tie","higher")})
        for size in ("1","2","5"):
            a=Counter(t["decision"+size] for t in g)
            states=("hit","miss","unsupported","clear","ineligible","unstable","unresolved")
            assert set(a)<=set(states)
            rec.update({k+size:a[k] for k in states})
            rec["resolved"+size]=sum(a[k] for k in states[:4])
        yield rec


def summaries(effects):
    for (phase,),group in sorted(by(effects,("phase",)).items()):
        for part,table in strata(group):
            for z in collapse(table):
                yield dict(phase=phase,**part,**z)


def main(root=RESULTS,dest=ROOT,*,archived=True):
    tables=predictions(root,dest)
    tables["effects"]=list(evaluate(dest,tables["predictions"]))
    tables["summary"]=list(summaries(tables["effects"]))
    for key,table in tables.items():
        write_csv(dest/("address_"+key+".csv"),table)
    frozen=HERE/"address_predictions_frozen.csv"
    if archived:
        assert frozen.read_bytes()==(dest/"address_predictions.csv").read_bytes(), (
            "Predictions differ from the recorded source costs or old forward timings. "
            "Use --new-recording for independently measured inputs.")
    assert len(tables["summary"])==len(CLASSIFY)*len(PHASE)*3*3*2
    print("Address transfer",len(tables["targets"]),"settings",
          "matched frozen forecasts" if archived else "new costs")


if __name__=="__main__":
    from argparse import ArgumentParser
    cli=ArgumentParser()
    cli.add_argument("--new-recording",action="store_true",help="Use the new baseline in a fresh measurement copy")
    main(archived=not cli.parse_args().new_recording)
