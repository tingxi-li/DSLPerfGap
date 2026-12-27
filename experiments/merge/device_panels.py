"""Immutable workload keys for the additional A100 panels with unmeasured device fields."""
from collections import Counter

from .devices import fingerprint,extend,validate
from .build import HERE
from .design import read
from .graph_report import ROOT
from .stats import write_csv
from .greedy_plan import KEYS,PR,documents,PHASES

COUNT={"framework":1800,"neighbors":4910,"light":1224,"greedy":210}


def row(which,meta,phase,primary,index,kind,inputs,args,report):
    key=dict(series=which,pr=meta["pr"],url=meta["url"],old=meta["old"],new=meta["new"],
             phase=phase,primary=int(primary),index=index,kind=kind,inputs=inputs)
    assert len(meta["old"])==len(meta["new"])==40
    fields=dict(admitted=report.get("admitted",""),replay=report.get("replay",""),
                valid=report["valid"],stable=report.get("stable",""),label=report["label"],
                ratio1=report.get("ratio1","") if report["valid"]=="1" else "",
                ratio2=report.get("ratio2","") if report["valid"]=="1" else "")
    if fields["valid"]=="1":
        assert min(float(fields[k]) for k in ("ratio1","ratio2"))>0
    return dict(**key,fingerprint=fingerprint(dict(**key,arguments=args)),**extend(fields))


def source():
    base={str(x["pr"]):x for x in read(HERE/"framework_frame.csv") if x["action"]=="attempt"}
    assert len(base)==40
    urls={x["url"] for x in read(HERE/"neighbors_origins.csv")}
    more={x["pr"]:x for x in read(HERE/"review_claims.csv") if x["url"] in urls}
    assert not set(base).intersection(more) and len(more)==9
    choices={**base,**more}
    assert {x["url"] for x in choices.values()}>=urls
    light={x["pr"]:dict(pr=x["pr"],url=x["url"],old=x["parent"],new=x["merge"])
           for x in read(HERE/"light_frame.csv") if x["decision"] in ("paired","approximate")}
    assert len(light)==6
    return choices,light


def load(folder,name):
    return read(folder/(name+".csv"))


def fw(folder,meta):
    plan={(x["pr"],x["index"]):x for x in read(HERE/"framework_grid.csv")}
    gate={(x["pr"],x["phase"]):x for x in load(folder,"framework_changes")}
    for x in load(folder,"framework_inputs"):
        p,i,m=x["pr"],x["index"],x["phase"]
        q=plan[p,i]
        assert all(x[k]==v for k,v in q.items())
        stage="developer" if int(x["dev"]) else "held" if int(x["core"]) else "public" if int(x["public"]) else "extra"
        label=("invalid" if not int(x["valid"]) else "loss" if int(x["harmed"]) else
               "gain" if int(x["gain"]) else "other")
        report=dict(x,admitted=gate[p,m]["primary"],replay=gate[p,m]["primary"],label=label)
        yield row("framework",meta[p],m,m=="graph",i,stage,"framework_grid.csv",q,report)


def nearby(folder,meta):
    grid={(x["pr"],x["index"]):x for x in read(HERE/"neighbors_grid.csv")}
    gate={(x["pr"],x["phase"]):x["replay"] for x in load(folder,"neighbors_panels")}
    for x in load(folder,"neighbors_inputs"):
        p,i,m=x["pr"],x["index"],x["phase"]
        q=grid[p,i]
        assert all(x[k]==v for k,v in q.items() if k!="params")
        report=dict(x,admitted="1",replay=gate[p,m],label=x["status"])
        yield row("neighbors",meta[p],m,x["primary"]=="1",i,q["overlap"],"neighbors_grid.csv",q,report)


def light(folder,meta):
    grid={(x["pr"],x["index"]):x for x in read(HERE/"light_grid.csv")}
    gate={(x["pr"],x["phase"]):x for x in load(folder,"light_panels")}
    for x in load(folder,"light_inputs"):
        p,i,m=x["pr"],x["index"],x["phase"]
        q=grid[p,i]
        assert all(x[k]==v for k,v in q.items())
        status=gate[p,m]
        report=dict(x,admitted=status["primary_admission"],replay=status["admit"],label=x["status"])
        yield row("light",meta[p],m,m=="graph",i,q["source"],"light_grid.csv",q,report)


def greedy(folder,meta):
    models={model:[v for v in read(HERE/"warper_assets.csv") if v["model"]==model] for model in KEYS}
    for x in load(folder,"greedy_cells"):
        key=x["model"]
        m=x["phase"]
        assert m in PHASES
        args={k:x[k] for k in ("model","context","prefix","batch","prompt","vocab")}
        args.update(checkpoint=models[key],documents=[documents(key,r,int(x["batch"])) for r in (0,1,2)])
        index=".".join(x[k] for k in ("model","context","batch"))
        yield row("greedy",meta[str(PR)],m,m=="full",index,x["context"],
                  "greedy_plan.py",args,x)


def main(folder=ROOT):
    earlier,last=source()
    for name,func,base in (("framework",fw,earlier),("neighbors",nearby,earlier),
                           ("light",light,last),("greedy",greedy,last)):
        grid=list(func(folder,base))
        validate(grid,COUNT[name])
        assert sum(q["primary"] for q in grid)==dict(framework=900,neighbors=2455,light=408,greedy=30)[name]
        write_csv(folder/("device_"+name+".csv"),grid)
        print(name,len(grid),Counter(t["phase"] for t in grid))


if __name__=="__main__":
    main()
