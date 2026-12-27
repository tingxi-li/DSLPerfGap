"""Clock contrasts on isolated MLPs with a matched first-parent input."""
from argparse import ArgumentParser
from pathlib import Path

from .build import RESULTS
from .clock_checks import health,quality
from .clock_design import ARMS,CALLS,COUNT,ROUNDS,SETTINGS,SHAPES
from .clock_inputs import cells
from .clock_report import M,effects,reduce,status
from .graph_report import by
from .mlp_queue_design import PRE,FOLDER
from .mlp_queue_suite import read
from .stats import write_csv


def observe(unit,checks,records):
    rows=[dict(zip(map(tuple,r["order"]),r["samples"],strict=True)) for r in records]
    ok=quality(unit["pr"],checks) and checks["dynamic"]["exact"]
    verified=sum(v["exact"] for row in rows for v in row.values())
    calls=sum(map(len,rows))
    q=dict(**unit,verified=verified,forwards=calls,valid=int(ok and calls==verified),
           exact=int(checks["pair"]["exact"]),l2=checks["pair"]["rel_l2"],
           strict=int(checks["pair"]["strict"]),blocks=len(rows))
    for c in CALLS:
        for a in ARMS:
            q[c+"_"+a]=sum(x["lead",c,a]["pending"] for x in rows)
    return q,[dict(**unit,metric=k,**v) for k,v in reduce(rows).items()]


def collect(spec,observed,group):
    def total(k):
        return sum(t[k] for t in observed)
    assert len(observed)==M
    q=dict(**spec,n=M,exact=total("exact"),valid=total("valid"),strict=total("strict"),
           peak=max((x["l2"] for x in observed if x["l2"] is not None),default=None),
           blocks=total("blocks"),forwards=total("forwards"),verified=total("verified"))
    metrics=effects(spec,by(group,("metric",)),q["valid"]==M,False)
    for z in metrics.values():
        del z["matched"]
    for c in CALLS:
        for a in ARMS:
            q[c+"_"+a]=total(c+"_"+a)
        q[c+"_ready"]=int(all(q[c+"_"+a]==q["blocks"] for a in ARMS))
    for k in ("status","margin2","margin5","relaxed"):
        suffix="" if k=="status" else "_"+k
        for c in CALLS:
            pair=status(metrics[c+"_event"][k],metrics[c+"_lead"][k])
            q[c+"_before_after"+suffix]=pair
            q[c+"_confirmed"+suffix]=int(q[c+"_ready"] and pair in ("gain_loss","loss_gain"))
        for edge in ("wall","event","lead"):
            q[edge+suffix]=status(metrics["graph_"+edge][k],metrics["eager_"+edge][k])
    return list(metrics.values()),q


def main(dest,root=RESULTS,pre=PRE):
    folder=root/FOLDER.name
    checks,docs,comparisons,settings=[],[],[],[]
    for p,m in SETTINGS:
        assert health(p,read(pre,p,m,3,root))[:2]==(0,0)
        raw={r:read(folder,p,m,r,root) for r in ROUNDS}
        for h in SHAPES:
            spec=dict(pr=p,model=m,layer=COUNT[m]//14,shape=h)
            observed,group=[],[]
            for r in ROUNDS:
                for i,item in enumerate(cells(r)):
                    unit=dict(**spec,run=r,request=i,doc=item["doc"])
                    q,g=observe(unit,*raw[r][h,i])
                    observed.append(q)
                    group.extend(g)
            summary,y=collect(spec,observed,group)
            settings.append(y)
            comparisons.extend(summary)
            checks.extend(observed)
            docs.extend(group)
    assert (len(checks),len(docs),len(comparisons),len(settings))==(864,10368,288,24)
    for tag,rows in (("validation",checks),("requests",docs),("effects",comparisons),("matched",settings)):
        write_csv(dest/f"mlp_queue_{tag}.csv",rows)


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("--dest",type=Path,default=RESULTS/"tables")
    main(cli.parse_args().dest)
