"""Compare frozen full-model predictions to direct eight-call programs."""
from argparse import ArgumentParser
from math import ceil,floor
from pathlib import Path
from statistics import mean,median

from . import mix_design as plans
from .build import RESULTS
from .design import read
from .graph_report import by,ROOT
from .mix_check import ARMS,B,BASE,parse,validity
from .mix_inputs import anchors
from .stats import write_csv

GROUPS=("model","pr","k","style","contrast")
MAIN=("new","route","route_vs_new")
SHIFTS=(*ARMS,"effect")


def priors(z):
    out={}
    for (model,),rows in by(z,("model",)).items():
        a,b=sorted(rows,key=lambda x:int(x["endpoint"]))
        d0,d1=[float(u["delta"]) for u in (a,b)]
        x,y=[float(u["old_us"]) for u in (a,b)]
        assert x>0 and y>0 and d0<0<d1
        out[model]=dict(a=x,b=y,d0=d0,d1=d1,p=-d0/(d1-d0))
    return out


def predict(p,k,contrast):
    a,b=B-k,k
    base=a*p["a"]+b*p["b"]
    changes={"new":a*p["d0"]+b*p["d1"],"route":a*p["d0"],"route_vs_new":-b*p["d1"]}
    delta=changes.get(contrast,0.)
    return delta,100*delta/base


def diff(base,contrast,t,spread):
    if contrast=="aa":
        return t["aa"]-t["old"],t["old"]
    if contrast in ("new","route"):
        return t[contrast]-t[base],t[base]
    if contrast=="route_vs_new":
        return t["route"]-t["new"],t[base]
    arm=contrast.removeprefix("order_")
    assert arm in SHIFTS
    if arm=="effect":
        d=t["new"]-t[base]-(spread["new"]-spread[base])
    else:
        d=t[arm]-spread[arm]
    return d,spread[base]


def linked(checks,measurements):
    valid={(m,r,g,endpoint):all(v["valid"] for v in tests) for (m,r,g,endpoint),tests in
           by(checks,("model","run","group","endpoint")).items()}
    for (m,p,r,g),z in by(measurements,("model","pr","run","group")).items():
        index={(t["k"],t["style"],t["shift"]):t["samples"] for t in z}
        assert len(index)==len(z)==len(plans.SHAPES)*B
        for k,style in plans.SHAPES:
            ok=(not k or valid[m,r,g,1]) and (k==B or valid[m,r,g,0])
            names=["aa",*MAIN]
            if style=="group":
                names.extend(["order_"+a for a in SHIFTS])
            for key in names:
                for base in ("old",) if key=="aa" else BASE:
                    pairs=[diff(base,key,index[k,style,i],index[k,"spread",i]) for i in range(B)]
                    delta=[d for d,_ in pairs]
                    ref=[a for _,a in pairs]
                    e=[d/a*100 for d,a in pairs]
                    yield dict(model=m,pr=p,run=r,group=g,valid=int(ok),k=k,style=style,contrast=key,
                               base=base,pct=median(e),delta=median(delta),old_us=median(ref),
                               mean_delta=mean(delta),mean_pct=100*mean(delta)/mean(ref),mean_base=mean(ref),
                               min_pct=min(e),max_pct=max(e))


def group_predictions(table,historical):
    for (m,r,g,base),rows in by(table,("model","run","group","base")).items():
        anchors={t["k"]:t for t in rows if t["k"] in (0,B) and t["contrast"]=="new"}
        live=dict(a=anchors[0]["old_us"],b=anchors[B]["old_us"],d0=anchors[0]["delta"],d1=anchors[B]["delta"])
        for t in rows:
            pin,actual=t["contrast"],t["pct"]
            k=t["k"]
            for name,formula,count in (("prior",historical[m],k),("same",live,k)):
                d,forecast=predict(formula,count,pin)
                if name=="same":
                    d/=B
                t[name+"_pct"]=forecast
                t[name+"_delta"]=d
                t[name+"_error"]=abs(forecast-actual)
                t[name+"_signed"]=actual-forecast
    return table


def estimates(g):
    assert len({v["group"] for v in g})==len(g)==plans.SETS
    data={k:median(v[k] for v in g) for k in ("pct","delta","old_us","prior_error","same_error","prior_pct",
                                            "same_pct","prior_delta","same_delta")}
    return dict(**data,groups=sum(v["valid"] for v in g),valid=int(all(v["valid"] for v in g)),
                low=min(v["pct"] for v in g),high=max(v["pct"] for v in g),
                mean_delta=mean(v["mean_delta"] for v in g),
                mean_pct=100*sum(v["mean_delta"] for v in g)/sum(v["mean_base"] for v in g))


def runs(table):
    keys=(*GROUPS,"base","run")
    for kv,g in sorted(by(table,keys).items()):
        yield dict(**dict(zip(keys,kv)),**estimates(g))


def decision(valid,stable,lo,hi,cutoff):
    assert lo<=hi
    if not valid:
        return "invalid"
    if not stable:
        return "unstable"
    if hi< -cutoff:
        return "lower"
    if lo>cutoff:
        return "higher"
    if lo>=-cutoff and hi<=cutoff:
        return "inside"
    return "unresolved"


def summarize(out):
    def drift(z,style=None):
        return max(abs(t["pct"]) for t in z if t["run"]!=0 and (style is None or style==t["style"]))
    aa=by((q for q in out if q["contrast"]=="aa"),("model","k"))
    for fields,z in sorted(by(out,GROUPS).items()):
        row=dict(zip(GROUPS,fields))
        model,_,k,style,name=fields
        old=aa[model,k]
        assert len(old)==3*(2 if 2<=k<=6 else 1)
        bound=drift(old,None if name.startswith("order_") else style)
        selected=[t for t in z if t["run"]>0]
        main=[t for t in selected if t["base"]=="old"]
        assert len(main)==2 and len(selected)== (2 if name=="aa" else 4)
        eligible=all(t["valid"] for t in z)
        lo,hi=min(t["low"] for t in selected),max(t["high"] for t in selected)
        row.update({key:mean(t[key] for t in main) for key in (
            "pct","delta","old_us","mean_pct","mean_delta","prior_pct","prior_delta","same_pct","same_delta",
            "prior_error","same_error")})
        row.update(valid=int(eligible),stable=int(bound<1),max_drift=bound,low=lo,high=hi,
                   sign=decision(eligible,bound<1,lo,hi,0),material=decision(eligible,bound<1,lo,hi,1),
                   screen=next(t["pct"] for t in z if not t["run"] and t["base"]=="old"),
                   run1=main[0]["pct"],run2=main[1]["pct"],per_forward=row["delta"]/B,
                   forecast_gap=row["pct"]-row["prior_pct"])
        yield row


def crossings(results,formula):
    for m,p in formula.items():
        points={q["k"]:q for q in results if q["contrast"]=="new" and q["model"]==m and q["style"]=="spread"}
        assert set(points)==set(range(B+1))
        a,b=floor(p["p"]*B),ceil(p["p"]*B)
        left,right=points[a],points[b]
        for level in ("sign","material"):
            low=[j for j,x in points.items() if x[level]=="lower"]
            high=[j for j,x in points.items() if x[level]=="higher"]
            yield dict(model=m,pr=left["pr"],criterion=level,p=p["p"],below=a,above=b,
                       at_lower=left[level],at_upper=right[level],
                       confirmed=int(left[level]=="lower" and right[level]=="higher"),
                       last_lower=max(low,default=None),first_higher=min(high,default=None),
                       opposite=int(bool(low and high and max(low)>min(high))),
                       clean=sum(q["valid"] and q["stable"] for q in points.values()),
                       n_lower=len(low),n_higher=len(high),n_inside=sum(t[level]=="inside" for t in points.values()),
                       mean_gap=mean(abs(t["forecast_gap"]) for t in points.values()),
                       max_gap=max(abs(t["forecast_gap"]) for t in points.values()))


def preflight(folder,design=plans,validator=validity):
    for m in design.MODELS:
        z,_,_=parse(folder,m,0,True,design,validator)
        print(m,len(z),"checks",sum(not v["valid"] for v in z),"outside tolerance",
              len({(v["slot"],v["group"],v["endpoint"]) for v in z if not v["valid"]}),"affected inputs")


def analyze(root,dest,folder,design=plans,validator=validity):
    design.validate()
    given=read(design.PRED)
    prior=priors(given)
    assert set(prior)==set(design.MODELS)
    checks,timings=[],[]
    for m in design.MODELS:
        seen=[]
        for r in range(3):
            z,obs,ids=parse(root/folder,m,r,False,design,validator)
            checks.extend(z)
            timings.extend(obs)
            seen.extend(ids)
        assert len(set(seen))==len(seen)==B*plans.SETS*3
    stats=group_predictions(list(linked(checks,timings)),prior)
    processes=list(runs(stats))
    summary=list(summarize(processes))
    cut=list(crossings(summary,prior))
    assert len(summary)==len(design.MODELS)*(4*14+5*5)
    for name,values in (("checks",checks),("groups",stats),("runs",processes),("effects",summary),("crossings",cut)):
        write_csv(dest/f"{folder}_{name}.csv",values)
        print(folder,name,len(values))
    for q in cut:
        print(q["model"],q["criterion"],round(q["p"],3),q["at_lower"],q["at_upper"],q["confirmed"])


def main(root=RESULTS,dest=ROOT):
    assert read(plans.PRED)==[{k:str(v) for k,v in t.items()} for t in anchors(dest)]
    analyze(root,dest,"mix")


if __name__=="__main__":
    cli=ArgumentParser()
    cli.add_argument("--smoke",type=Path)
    args=cli.parse_args()
    preflight(args.smoke) if args.smoke else main()
