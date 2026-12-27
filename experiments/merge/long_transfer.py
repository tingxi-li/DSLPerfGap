"""Repeated-call forward accounting for the 8K attention operator."""
from math import isfinite

from .build import RESULTS,HERE
from .design import read
from .graph_report import ROOT
from .long_design import MODELS,GEOMETRY,LENGTH
from .long_report import PAIRS
from .stats import data,write_csv

EDITS={("old","new"):16828,("before_split","split"):19152,("split","causal"):20308}
NAMES={"q25_3":36,"q3":28,"smol17":24}


def counts(root,models=MODELS):
    for model in models:
        layers=set()
        for r in range(3):
            f=root/"long_prompt"/f"{model}-{r}.jsonl.gz"
            z=data(f)
            assert z[1]["model"]==model and z[1]["run"]==r
            v,=[x for x in z if x["kind"]=="cases"]
            layers.add(v["layers"])
        assert layers=={NAMES[model]}
        yield model,layers.pop()


def predict(local,model,n):
    unit=float(local["old_us"])
    base=float(model["old_us"])
    direct=float(local["ratio"])
    extra=n*float(local["delta"])
    assert all(isfinite(x) for x in (unit,base,direct,extra))
    assert n>0 and unit>0 and base>0 and direct>0
    return dict(calls=n,share=n*unit/base,baseline_us=base,unit_us=unit,
                delta_us=extra,naive=direct,scaled=1+extra/base)


def decision(r):
    return int(r>1.01)-int(r<.99)


def evaluate(pred,valid,actual,lo,hi):
    out=dict(ok=int(valid),actual=actual,low=lo,high=hi)
    if not valid:
        return out
    out["material"]=int(lo>1.01)-int(hi<.99)
    for k in ("naive","scaled"):
        x=pred[k]
        out[k+"_error_pp"]=100*abs(x-actual)
        out[k+"_decision"]=decision(x)
        out[k+"_inside"]=int(lo<=x<=hi)
    return out


def eligible(*rows):
    return all(int(t["valid"]) and int(t["stable"]) for t in rows)


def mapping(z,fields):
    out={}
    for v in z:
        if int(v["chunk"])!=LENGTH or int(v["length"])!=LENGTH:
            continue
        name=v["shape"]
        assert tuple(int(v[k]) for k in ("heads","kv","d"))==GEOMETRY[name]
        assert v["model"] in ("grid",name)
        k=tuple(v[f] for f in fields)
        assert k not in out
        out[k]=v
    return out


def projections(layers,processes,summary,records,docs):
    key=("model","shape","base","arm")
    indexed=mapping(processes,key+("run",))
    pairs=mapping(summary,key)
    requests=mapping(records,key+("run","sample"))
    source={(s["run"],s["request"]):s for s in docs}
    assert len(source)==len(docs)==18
    for name,n in layers.items():
        for a,b in PAIRS:
            raw=("grid",name,a,b)
            net=(name,name,a,b)
            trial=indexed[raw+("0",)]
            baseline=indexed[net+("0",)]
            held=pairs[net]
            ok=eligible(trial,baseline,held,pairs[raw])
            pred=predict(trial,baseline,n)
            role=("edit" if (a,b) in EDITS else "duplicate" if b=="aa"
                  else "bound" if b=="skip" else "snapshot")
            ids=dict(model=name,base=a,arm=b,pr=EDITS.get((a,b)),role=role)
            test=evaluate(pred,ok,*(float(held[k]) for k in ("ratio","lower","upper")))
            row=dict(**ids,**pred,**test,observed_delta_us=held["delta"])
            points=[]
            for r in ("1","2"):
                for j in range(6):
                    t=requests[net+(r,str(j))]
                    if ok:
                        assert int(t["valid"])
                    points.append(dict(**ids,run=r,sample=j,doc=source[r,str(j)]["doc"],ok=int(ok),
                                       **{f:pred[f] for f in ("naive","scaled")},
                                       actual=t["ratio"],actual_us=t["delta"]))
            yield row,points


def main(root=RESULTS,dest=ROOT):
    args=[read(dest/("long_"+t+".csv")) for t in ("runs","summary","raw")]
    z=list(projections(dict(counts(root)),*args,read(HERE/"long_docs.csv")))
    assert len(z)==len(PAIRS)*len(MODELS)
    write_csv(dest/"long_transfer.csv",[t for t,_ in z])
    write_csv(dest/"long_transfer_requests.csv",[x for _,d in z for x in d])
    print("8K accounting",len(z),"eligible",sum(t["ok"] for t,_ in z))


if __name__=="__main__":
    main()
