"""Confirmatory model, timer and index-distribution keys for later device runs."""
from .bags_design import MODES,seed
from .build import HERE
from .coat_design import MODELS,entry,images,sites
from .device_panels import row,source,load
from .devices import fingerprint,validate
from .design import read
from .graph_report import ROOT
from .light_clock_design import CYCLES,TESTS,inputs
from .segments_design import seed as reduction_seed
from .stats import write_csv
from .unflagged_plan import ALL,plan,inputs as documents,sites as positions


def coat(folder,meta):
    checkpoints={m:fingerprint(dict(entry=entry(m),sites=sites(m),images=[images(r) for r in range(3)])) for m in MODELS}
    for name in ("coat_models","coat_sites"):
        for t in load(folder,name):
            m=t["model"]
            arg={k:t[k] for k in ("model","batch","dtype","phase","site","layout","contrast")}
            key=".".join(arg[k] for k in ("model","batch","dtype","site","layout","contrast"))
            arg["checkpoint"]=checkpoints[m]
            primary=(t["phase"],t["contrast"],t["layout"])==("model","new","together")
            yield row("coat",meta["38602"],t["phase"],primary,key,t["layout"],"coat_design.py",arg,t)


def unflagged(folder,meta):
    args={(str(pr),model,str(x["index"])):x for pr,model in ALL for x in plan(pr,model,0)}
    weights=read(HERE/"unflagged_weights.csv")+read(HERE/"warper_assets.csv")
    weights+=[dict(x,model=x["source"]) for x in read(HERE/"nms_assets.csv") if x["kind"]=="weights"]
    for t in load(folder,"unflagged_effects"):
        p,m,i=t["pr"],t["model"],t["index"]
        q=args[p,m,i]
        assert all(t[k]==str(v) for k,v in q.items())
        files=[v for v in weights if v["model"]==m]
        assert files,m
        arg=dict(setting=q,sites=positions(q),weights=files,
                 inputs=[documents(m,r,q["batch"],q["context"]) for r in range(4)])
        v=dict(t,ratio1=t.get("estimate1",""),ratio2=t.get("estimate2",""))
        yield row("unflagged",meta[p],t["phase"],t["phase"]=="full",m+"."+i,
                  q["context"],"unflagged_plan.py",arg,v)


def light_clock(folder,meta):
    grid={(t["pr"],t["index"]):t for t in read(HERE/"light_grid.csv")}
    for t in load(folder,"light_clock_effects"):
        p,i,k=t["pr"],t["index"],t["test"]
        g=grid[p,i]
        assert all(t[x]==g[x] for x in g)
        primary=t["clock"]=="wall" and k in ("new","graph")
        args=dict(setting=g,arms=TESTS[k],lead=CYCLES,seeds=[inputs(int(p),r) for r in range(4)])
        yield row("light_clock",meta[p],t["clock"],primary,i+"."+k,g["source"],"light_grid.csv",args,t)


def bags(folder,meta):
    records={t["pr"]:dict(pr=t["pr"],url=t["url"],old=t["parent"],new=t["first_parent"])
             for t in read(HERE/"bags_sources.csv") if t["side"]=="new"}
    assert len(records)==2
    grid={t["index"]:t for t in read(HERE/"bags_grid.csv")}
    graphs=read(HERE/"bags_graphs.csv")
    for t in load(folder,"bags_cells"):
        p,i=t["pr"],t["index"]
        q=grid[i]
        assert all(t[k]==v for k,v in q.items())
        args=dict(setting=q,mode=MODES[int(p)],seeds=[seed(int(p),r) for r in range(4)],
                  data=[g for g in graphs if g["graph"]==q["graph"] and g["orientation"]==q["orientation"]
                        and g["order"]==q["policy"]])
        assert len(args["data"])==(4 if q["graph"] else 0)
        yield row("bags",records[p],t["phase"],t["phase"]=="write",i,q["policy"],"bags_grid.csv",args,t)


def segments(folder,meta):
    t,=[v for v in read(HERE/"segments_sources.csv") if v["side"]=="new"]
    src=dict(pr=t["pr"],url=t["url"],old=t["parent"],new=t["revision"])
    grid={q["index"]:q for q in read(HERE/"segments_grid.csv")}
    transfers=read(HERE/"bags_grid.csv")
    for t in load(folder,"segments_cells"):
        i=t["index"]
        q=grid[i]
        assert all(t[k]==v for k,v in q.items())
        args=dict(setting=q,seeds=[reduction_seed(r) for r in range(4)])
        if q["origin"]!="-1":
            args["parent"]=transfers[int(q["origin"])]
            assert args["parent"]["index"]==q["origin"]
        yield row("segments",src,t["phase"],t["phase"]=="write",i,q["family"],"segments_grid.csv",args,t)


def main(folder=ROOT):
    a,b=source()
    manifest=[]
    for test,n,k in ((coat,10740,20),(unflagged,160,56),(light_clock,5076,282),(bags,968,438),(segments,1145,459)):
        rows=list(test(folder,{**a,**b}))
        validate(rows,n)
        assert sum(t["primary"] for t in rows)==k
        write_csv(folder/("device_"+test.__name__+".csv"),rows)
        manifest.extend(rows)
        print(test.__name__,n,k)
    validate(manifest,18089)


if __name__=="__main__":
    main()
