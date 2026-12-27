"""Costed stopping rules for new tests next to the same published inputs."""
from bisect import bisect_left
from math import comb, fsum, isclose, isfinite, sqrt
from random import Random

from .neighbors_budget_design import verify, schedules, POLICIES, BUDGETS, COSTS, TRIALS
from .neighbors_design import FRAME, read
from .graph_report import ROOT, by
from .stats import write_csv

METHODS=(*POLICIES,"uniform")
MEASURES=("alarm","hit","located","miss","unconfirmed","unsupported","tests","seconds",
          "over","over_seconds")
BINS=(("count",BUDGETS),("seconds",COSTS))
SEED=310670000


def outcome(harm,alarm,located,tests,seconds,over_seconds=0.0):
    """Each alarm is classified once, including when the first alarm is on the wrong input."""
    hit=harm*alarm
    return dict(alarm=alarm,hit=hit,located=located,miss=harm-hit,unconfirmed=hit-located,
                unsupported=alarm-hit,tests=tests,seconds=seconds,over=int(over_seconds>0),
                over_seconds=over_seconds)


def exact(ids,k):
    """Uniform permutation, truncated on first alarm or k tests. Mean time includes the alarm."""
    n=len(ids)
    k=min(n,k)
    assert k>0
    a=sum(r[0] for r in ids)
    harm=int(any(r[1] for r in ids))
    w=sum(r[1] for r in ids if r[0])
    positives=fsum(r[2] for r in ids if r[0])
    negatives=fsum(r[2] for r in ids if not r[0])
    mean=negatives/(n-a) if n>a else 0
    h=(comb(n,k)-comb(n-a,k))/comb(n,k)
    cost=tests=0.
    # Given survival to step j+1, the first j inputs were a uniform subset
    # of non-alarms. Their mean cost equals the original non-alarm mean.
    for j in range(min(k,n-a+1)):
        alive=comb(n-a,j)/comb(n,j)
        tests+=alive
        cost+=alive*(positives+(n-a-j)*mean)/(n-j)
    return outcome(harm,h,h*w/a if a else 0.,tests,cost)


def trace(order,values,limit):
    """Return complete prefix to first alarm, first overrun of largest cap, or exhaustion."""
    finish=[]
    elapsed=0.
    alarm=located=0
    for i in order:
        alarm,loss,cost=values[i]
        elapsed+=cost
        finish.append(elapsed)
        if alarm or elapsed>=limit:
            located=alarm*loss
            break
    return finish,alarm,located


def stop(prefix,harm,kind,k):
    finish,alarm,located=prefix
    if kind=="count":
        m=min(k,len(finish))
        ok=int(m==len(finish))
        over=0.
    else:
        assert kind=="seconds"
        m=min(bisect_left(finish,k)+1,len(finish))
        ok=int(finish[-1]<=k)
        over=max(0.,finish[m-1]-k)
    return outcome(harm,ok*alarm,ok*located,m,finish[m-1],over)


def timed(values,p,bounds=COSTS,trials=TRIALS):
    """Use the same permutation at each time limit for this PR."""
    assert trials>=2 and min(bounds)>0
    population=sorted(values)
    harm=int(any(x[1] for x in values.values()))
    rng=Random(SEED+p)
    accum={k:dict.fromkeys(MEASURES,0.) for k in bounds}
    for _ in range(trials):
        order=population.copy()
        rng.shuffle(order)
        prefix=trace(order,values,max(bounds))
        for k in bounds:
            measures=stop(prefix,harm,"seconds",k)
            for name,v in measures.items():
                accum[k][name]+=v
    return {k:{key:t/trials for key,t in totals.items()} for k,totals in accum.items()}


def poisson_binomial(probs):
    """Central 95% random range of counts on a fixed panel, independent permutations by PR."""
    pdf=[1.]
    for p in probs:
        assert 0<=p<=1
        pdf=[v*(1-p)+u*p for u,v in zip([0.,*pdf],[*pdf,0.],strict=True)]
    assert isclose(fsum(pdf),1.)
    def quantile(v):
        return next(j for j in range(len(pdf)) if fsum(pdf[:j+1])>=v-1e-14)
    return quantile(.025),quantile(.975)


def ensure(d,harm,n):
    assert isclose(d["hit"]+d["miss"],harm)
    assert isclose(d["unconfirmed"]+d["located"],d["hit"])
    assert isclose(d["hit"]+d["unsupported"],d["alarm"])
    assert all(d[k]>=-1e-14 and isfinite(d[k]) for k in MEASURES)
    assert 0<=d["over"]<=1 and 0<=d["alarm"]<=1 and .99999999<=d["tests"]<=n+1e-7
    assert d["seconds"]>d["over_seconds"]


def one(p,cases,panel):
    _,orders,unseen=schedules(p)
    values={int(t["index"]):(int(t["alarm"]),int(t["loss"]),float(t["cost"])) for t in cases}
    n=len(values)
    assert n==len(cases)==int(panel["additional"])
    assert all(set(seq)==set(values) and len(seq)==n for seq in orders.values())
    assert all(a in (0,1) and h in (0,1) and s>0 and isfinite(s) for a,h,s in values.values())
    assert sum(v[1] for v in values.values())==int(panel["loss"])
    assert sum(a*h for a,h,s in values.values())==int(panel["located"])
    harm=int(int(panel["loss"])>0)
    possible=int(int(panel["located"])>0)
    meta=dict(pr=p,sample=panel["sample"],phase=panel["phase"],n=n,harm=harm,possible=possible,
              unseen=unseen,replay=int(panel["replay"]),repeat=int(panel["repeat"]))
    simulation=timed(values,p)
    for rule in METHODS:
        if rule!="uniform":
            chain=orders[rule]
            prefix=trace(chain,values,float("inf"))
        for kind,levels in BINS:
            for k in levels:
                sampled=rule=="uniform" and kind=="seconds"
                record=dict(**meta,policy=rule,kind=kind,limit=k,draws=TRIALS if sampled else 0)
                if rule=="uniform":
                    d=exact(list(values.values()),k) if kind=="count" else simulation[k]
                    j=""
                    start=""
                else:
                    d=stop(prefix,harm,kind,k)
                    start=chain[0]
                    j=chain[d["tests"]-1] if d["alarm"] else ""
                ensure(d,harm,n)
                assert d["located"]<=possible
                se=sqrt(d["located"]*(1-d["located"])/(TRIALS-1)) if sampled else 0.
                yield dict(**record,**d,start=start,first=j,mc_se=se)


def summary(rows):
    keys=["sample","policy","kind","limit"]
    for dims,pr in by(rows,keys).items():
        sample,rule,kind,k=dims
        assert len(set(x["pr"] for x in pr))==len(pr)==(9 if sample=="later" else 8)
        t=dict(zip(keys,dims,strict=True))
        t.update(changes=len(pr),draws=pr[0]["draws"])
        for m in ("n","harm","possible","unseen","replay","repeat",*MEASURES):
            t[m]=fsum(x[m] for x in pr)
        t["mc_se"]=sqrt(fsum(x["mc_se"]**2 for x in pr))
        for label in ("hit","located","unsupported"):
            low,high=poisson_binomial(x[label] for x in pr)
            t[label+"_lo"]=low
            t[label+"_hi"]=high
        t["locate_miss"]=t["harm"]-t["located"]
        t["mean_seconds"]=t["seconds"]/len(pr)
        t["mean_tests"]=t["tests"]/len(pr)
        t["over_fraction"]=t["over"]/len(pr)
        yield t


def main(dest=ROOT):
    verify()
    prior={int(t["pr"]):t for t in read(dest/"neighbors_panels.csv") if t["primary"]=="1"}
    assert set(prior)==set(FRAME)
    groups=by([t for t in read(dest/"neighbors_inputs.csv")
               if t["primary"]=="1" and t["overlap"]!="public"],["pr"])
    assert sum(map(len,groups.values()))==2284
    detail=[t for p in FRAME for t in one(p,groups[str(p),],prior[p])]
    totals=list(summary(detail))
    assert len(detail)==17*8*10 and len(totals)==2*8*10
    write_csv(dest/"neighbors_budget_prs.csv",detail)
    write_csv(dest/"neighbors_budgets.csv",totals)
    for row in totals:
        if row["kind"]=="count" and row["limit"]==2:
            print(row["sample"],row["policy"],"confirmed",round(row["located"],3),"/",int(row["harm"]))


if __name__=="__main__":
    main()
