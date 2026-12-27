"""Workload identities for the three follow-ups scheduled after the first perturbations."""
from .build import HERE
from .design import read
from .devices import validate
from .device_panels import source,row,load
from .graph_report import ROOT
from .greedy_plan import documents
from .rms_model_plan import MODELS
from .stats import write_csv


def matched(folder,meta):
    grid={(v["pr"],v["index"]):v for v in read(HERE/"triplets_grid.csv")}
    for v in load(folder,"triplets_cells"):
        p,i=v["pr"],v["index"]
        q=grid.pop((p,i))
        assert all(v[k]==x for k,x in q.items())
        data=dict(v,admitted=v["admit"],label=v["status"])
        yield row("triplets",meta[p],v["phase"],v["domain"]=="fresh",i,v["domain"],"triplets_grid.csv",q,data)
    assert not grid


def dispatch(folder,meta):
    grid={(z["pr"],z["index"]):z for z in read(HERE/"unit_dispatch_grid.csv")}
    for v in load(folder,"unit_dispatch_effects"):
        p,i=v["pr"],v["index"]
        g=grid[p,i]
        assert all(v[k]==x for k,x in g.items())
        args=dict(workload=g,contrast=v["comparison"],arm=v["arm"],reference=v["reference"])
        primary=v["comparison"]=="native" and v["phase"]=="cold"
        yield row("unit_dispatch",meta[p],v["phase"],primary,i+"."+v["comparison"],
                  g["topic"],"unit_dispatch_grid.csv",args,v)


def rms(folder,meta):
    weights=read(HERE/"warper_assets.csv")
    runs={(x["model"],x["index"],x["contrast"],x["phase"],x["run"]):x for x in load(folder,"rms_model_runs")}
    for v in load(folder,"rms_model_cells"):
        model,i,c,m=(v[k] for k in ("model","index","contrast","phase"))
        assert model in MODELS and int(v["sites"])==MODELS[model]
        args={k:v[k] for k in ("model","batch","prompt","width","vocab","prefix","sites","arm","ref","contrast")}
        args.update(checkpoint=[x for x in weights if x["model"]==model],epsilon="1e-5",dtype="bf16",
                    documents=[documents(model,r,int(v["batch"])) for r in range(4)])
        record=v.copy()
        for r in ("0","1","2"):
            rec=runs.pop((model,i,c,m,r))
            assert (rec["arm"],rec["ref"])==(v["arm"],v["ref"])
            record["ratio"+r]=rec["main_ratio"]
        yield row("rms_model",meta["77098"],m,c=="all" and m=="model",".".join((model,i,c)),
                  v["context"],"rms_model_plan.py",args,record)
    assert not runs


def main(folder=ROOT):
    a,b=source()
    assert not set(a)&set(b)
    all_rows=[]
    for name,fn,total,primary in (("triplets",matched,2835,1404),("unit_dispatch",dispatch,2112,128),("rms_model",rms,304,16)):
        data=list(fn(folder,{**a,**b}))
        validate(data,total)
        assert sum(t["primary"] for t in data)==primary
        all_rows.extend(data)
        write_csv(folder/("device_"+name+".csv"),data)
        print(name,len(data),primary)
    validate(all_rows,5251)


if __name__=="__main__":
    main()
