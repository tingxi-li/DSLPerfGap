"""Post-hoc finite-panel budget audit on the two-framework extension."""
from math import comb
import numpy as np

from .design import read,rank_grid
from .framework_design import POLICIES
from .graph_report import ROOT,by
from .stats import write_csv

ORDERS=(*POLICIES,"observed","uniform")
LIMITS=(.05,.1,.25,.5,1.,2.,5.)
BUDGETS=(1,2,3,5,8,16)


def counts(n,hits,k):
    return 1-comb(n-hits,k)/comb(n,k)


def pmf(prob):
    # Distribution of the number of PRs hit by independent random subsets.
    val=np.array([1.])
    for p in prob:
        assert 0<=p<=1
        val=np.convolve(val,np.array([1-p,p]))
    assert np.isclose(val.sum(),1.)
    return val


def random_time(alarms,truth,price,limits=LIMITS):
    """Sum over the exact sets of preceding non-alarms, no Monte Carlo."""
    n=len(alarms)
    a=np.asarray(alarms,dtype=bool)
    t=np.asarray(truth,dtype=bool)
    c=np.asarray(price,dtype=float)
    assert c.shape==a.shape==t.shape==(n,) and n>0 and np.all(c>0)
    assert np.all(np.isfinite(c))
    # Sum with long double so even a sub-ulp difference near a budget
    # is not introduced by the binomial weighting of the states.
    previous=np.zeros(1,dtype=np.longdouble)
    length=np.zeros(1,dtype=int)
    for x in c[~a]:
        previous=np.concatenate((previous,previous+np.longdouble(x)))
        length=np.concatenate((length,length+1))
    active=length<n
    previous=previous[active]
    length=length[active]
    weights=np.asarray([1/comb(n,j) for j in range(n)])[length]
    next_w=weights/(n-length)
    total=np.sum(c,dtype=np.longdouble)
    for b in limits:
        assert b>0
        started=previous<b
        expected=float(weights[started].sum())
        seconds=float(np.sum(next_w[started]*(total-previous[started])))
        success=located=over=0.
        # Each set S of previously completed non-alarms is reached with
        # probability 1/C(n,|S|). Its last item costs sum(S)/|S| in expectation.
        full=(length>0)&(previous<=b)
        within=float(np.sum(weights[full]*previous[full]/length[full]))
        for j in np.flatnonzero(a):
            done=previous+c[j]<=b
            q=float(next_w[done].sum())
            success+=q
            within+=q*c[j]
            if t[j]:
                located+=q
            over+=float(next_w[started&~done].sum())
        # The run can also cross the deadline on a non-alarm. Count as
        # overrun exactly when it neither finishes nor detects by b.
        complete=float(not a.any() and total<=b)
        exhausted=float(weights[previous==b].sum())
        within+=complete*float(total)/n
        assert within<=b+1e-10 and within<=seconds+1e-10
        yield b,dict(alarm=success,located=located,starts=expected,seconds=seconds,within=within,
                     over=max(0.,1-success-complete-exhausted),late=over,setup=0.,ready=1.)


def timed(order,alarms,truth,cost,cap,setup=()):
    """Stop at first alarm. Charge the last started item in full even if late."""
    elapsed=np.longdouble(0)
    out=dict(alarm=0.,located=0.,starts=0.,seconds=0.,within=0.,over=0.,late=0.,setup=0.,ready=0.)
    for s in setup:
        if elapsed>=cap:
            return out
        elapsed+=np.longdouble(s)
        if elapsed<=cap:
            out["within"]=float(elapsed)
        out.update(seconds=float(elapsed),setup=float(elapsed),over=int(elapsed>cap))
    out["ready"]=int(elapsed<cap)
    for i in order:
        if elapsed>=cap:
            break
        elapsed+=np.longdouble(cost[i])
        if elapsed<=cap:
            out["within"]=float(elapsed)
        out.update(seconds=float(elapsed),over=int(elapsed>cap),starts=out["starts"]+1)
        if alarms[i]:
            out.update(alarm=int(elapsed<=cap),located=int(elapsed<=cap and truth[i]),late=int(elapsed>cap))
            break
    return out


def score(t,slow):
    assert t["located"]<=t["alarm"]+1e-10 and t["alarm"]<=1+1e-10
    return dict(**t,hit=t["alarm"]*slow,miss=(1-t["alarm"])*slow,
                false=t["alarm"]*(not slow),unconfirmed=t["alarm"]-t["located"])


def cases(seq):
    x=sorted(seq,key=lambda v:int(v["index"]))
    assert len(x)==17 and [int(t["index"]) for t in x]==list(range(17))
    assert all(int(t["core"]) and int(t["valid"]) for t in x)
    observed=[dict(index=int(t["index"]),rows=int(t["rows"]),span=int(t["span"]),width=int(t["width"]),
                   stratum=(t["old_path"],t["new_path"])) for t in x]
    rank_grid(observed)
    z=x[1:]
    orders={k:sorted(range(16),key=lambda j:int(z[j][k])) for k in POLICIES}
    orders["observed"]=sorted(range(16),key=lambda j:observed[j+1]["path"])
    alarms=[int(t["alarm"]) for t in z]
    truth=[int(t["harmed"]) for t in z]
    price=[float(t["seconds0"]) for t in z]
    setup=[float(t["setup_s"]) for t in z]
    measured=[float(t["wall_s"]) for t in z]
    assert np.allclose(np.array(setup)+measured,price)
    return alarms,truth,orders,price,setup,measured


def budget(seq):
    a,t,orders,price,setup,measured=cases(seq)
    for b,row in random_time(a,t,price):
        yield dict(policy="uniform",limit=b,**score(row,any(t)))
    for policy,order in orders.items():
        for b in LIMITS:
            if policy=="observed":
                row=timed(order,a,t,measured,b,setup)
            else:
                row=timed(order,a,t,price,b)
            yield dict(policy=policy,limit=b,**score(row,any(t)))


def subset(seq):
    a,t,orders,price,setup,measured=cases(seq)
    for k in BUDGETS:
        joint=[int(x and y) for x,y in zip(a,t)]
        for policy,ranks in orders.items():
            pick=ranks[:k]
            yield dict(policy=policy,budget=k,joint=int(any(joint[j] for j in pick)),
                       review=int(any(t[j] for j in pick)),indices="|".join(str(j+1) for j in pick))
        yield dict(policy="uniform",budget=k,joint=counts(16,sum(joint),k),
                   review=counts(16,sum(t),k),indices="")


def exact_paired(wins,losses):
    n=wins+losses
    return min(1.,2*sum(comb(n,i) for i in range(min(wins,losses)+1))/2**n)


def details(folder):
    baselines={(int(x["pr"]),x["policy"],int(x["budget"])):x for x in read(folder/"framework_strategy.csv")
               if x["phase"]=="graph"}
    locked={k[0] for k in baselines}
    assert len(locked)==22
    for name,phases in (("framework",("graph",)),("burst",("cold","repeat","eight"))):
        pool=read(folder/f"{name}_inputs.csv")
        frame=read(folder/f"{name}_changes.csv")
        public=read(folder/f"{name}_public.csv")
        for phase in phases:
            fresh={int(x["pr"]) for x in frame if x["phase"]==phase and int(x["primary"])}
            every={int(x["pr"]) for x in public if x["phase"]==phase and x["kind"]=="pair" and int(x["every"])}
            assert len(every)==6
            groups=by([x for x in pool if x["phase"]==phase and int(x["core"])],("pr",))
            for p in sorted(locked|fresh|every):
                seq=groups[str(p),]
                meta=dict(phase=phase,pr=p,op=seq[0]["op"],locked=int(p in locked),fresh=int(p in fresh),
                          every=int(p in every),harm=int(any(int(x["harmed"]) and not int(x["dev"]) for x in seq)))
                for t in subset(seq):
                    if phase=="graph" and p in locked:
                        old=baselines[p,t["policy"],t["budget"]]
                        assert abs(t["joint"]-float(old["joint"]))<1e-12 and t["indices"]==old["indices"]
                    yield "queries",dict(**meta,**t)
                if phase=="graph":
                    for t in budget(seq):
                        yield "times",dict(**meta,**t)


def totals(records):
    for key in ("locked","every"):
        active=[t for t in records if t[key]]
        for (policy,b),group in sorted(by(active,("policy","limit")).items()):
            keys=("harm","located","hit","miss","unconfirmed","false","alarm","seconds","within","setup","ready","over","late","starts")
            yield dict(panel=key,policy=policy,limit=b,n=len(group),**{k:sum(t[k] for t in group) for k in keys})


def inference(records):
    for key in ("locked","fresh","every"):
        active=[t for t in records if t[key]]
        for (phase,b),group in sorted(by(active,("phase","budget")).items()):
            for label in ("joint","review"):
                policy={k:{t["pr"]:t[label] for t in group if t["policy"]==k} for k in ORDERS}
                n=len(policy["uniform"])
                losses={t["pr"] for t in group if t["harm"]}
                dist=pmf(policy["uniform"].values())
                exp=sum(policy["uniform"].values())
                for k in ORDERS:
                    successes=policy[k]
                    total=sum(successes.values())
                    data=dict(panel=key,phase=phase,budget=b,endpoint=label,policy=k,
                              n=n,losses=len(losses),total=total,uniform=exp)
                    if k!="uniform":
                        data.update(tail=min(1.,float(dist[total:].sum())),
                                    hit_prs="|".join(map(str,sorted(p for p in successes if successes[p]))))
                        for alt in ("extremes","minimum"):
                            ab=policy[alt]
                            wins=sum(successes[p]>ab[p] for p in successes)
                            failures=sum(successes[p]<ab[p] for p in successes)
                            data.update({alt+"_wins":wins,alt+"_losses":failures,
                                         alt+"_two_sided":exact_paired(wins,failures)})
                    yield data


def main(root=None,dest=ROOT):
    rows=list(details(dest))
    timing=[v for k,v in rows if k=="times"]
    counts_=[v for k,v in rows if k=="queries"]
    for key,records in dict(queries=counts_,inference=list(inference(counts_)),
                            times=timing,limits=list(totals(timing))).items():
        write_csv(dest/f"fw_budget_{key}.csv",records)


if __name__=="__main__":
    main()
