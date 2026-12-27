"""S. Exact finite-menu expectations with charged follow-up tests.

A stage ending exactly at budget counts. No stage starts at the deadline.
Use integer nanoseconds to avoid order-sensitive floating point decisions.
"""
from dataclasses import dataclass
from functools import lru_cache
from math import comb,isclose

import numpy as np

from .policies import BUDGETS,COUNTS

STEPS=("alert","verify","resume")
NANO=10**9
LIMITS=tuple([("queries",k) for k in COUNTS]+[("seconds",x) for x in BUDGETS])
FIELDS=("started","completed","alarms","located","repeat_calls","verified","cleared",
        "seconds","over","over_s","calls","open","found","miss")


def ticks(t):
    v=round(float(t)*NANO)
    assert v>0 and v<2**46
    return v


@dataclass(frozen=True)
class Input:
    alarm: bool
    label: bool
    costs: tuple

    def stages(self,rule):
        assert rule in STEPS and len(self.costs)==3 and min(self.costs)>0
        return self.costs if rule!="alert" and self.alarm else self.costs[:1]

    def ends(self,rule):
        return self.alarm and (rule!="resume" or self.label)


@lru_cache(64)
def weights(n,m):
    # A non-terminal prefix can be empty, or any subset of the m permitted
    # predecessors. Weight includes the probability that the chosen item is next.
    assert 0<=m<n<=16
    cardinality=np.fromiter((i.bit_count() for i in range(1<<m)),dtype=np.uint8)
    per_size=np.array([1/(n*comb(n-1,s)) for s in range(m+1)])
    count_mass=[comb(m,s)*v for s,v in enumerate(per_size)]
    return np.cumsum(count_mass),per_size[cardinality]


class Access:
    def __init__(self,n,previous,randomized):
        if randomized:
            self.count,self.mass=weights(n,len(previous))
            cost=np.zeros(1,dtype=np.int64)
            for t in previous:
                cost=np.concatenate((cost,cost+t))
            indices=np.argsort(cost,kind="stable")
            cost=cost[indices]
            self.mass=self.mass[indices]
        else:
            self.count=np.r_[np.zeros(len(previous)),1.]
            cost=np.array([sum(previous)],dtype=np.int64)
            self.mass=np.ones(1)
        self.cost=cost
        self.cdf=np.r_[0.,np.cumsum(self.mass)]
        self.moment=np.r_[0.,np.cumsum(self.mass*cost)]

    def count_probability(self,k):
        return self.count[min(k,len(self.count))-1]

    def before(self,bound):
        return self.cdf[self.cost.searchsorted(bound,side="left")]

    def completed(self,bound):
        return self.cdf[self.cost.searchsorted(bound,side="right")]

    def overtime(self,before,limit):
        # Previous cost in (limit,before). The overrun is previous cost − limit.
        left=self.cost.searchsorted(limit,side="right")
        right=self.cost.searchsorted(before,side="left")
        assert left<=right
        amount=self.moment[right]-self.moment[left]-limit*(self.cdf[right]-self.cdf[left])
        return max(0.,amount)/NANO


def visits(inputs,rule,order=None):
    n=len(inputs)
    if order is None:
        for j,q in enumerate(inputs):
            previous=[sum(v.stages(rule)) for i,v in enumerate(inputs)
                      if i!=j and not v.ends(rule)]
            yield q,Access(n,previous,True)
    else:
        assert sorted(order)==list(range(n))
        previous=[]
        for j in order:
            q=inputs[j]
            yield q,Access(n,previous,False)
            if q.ends(rule):
                break
            previous.append(sum(q.stages(rule)))


def statistics(inputs,rule,order=None,limits=LIMITS):
    assert 1<=len(inputs)<=16 and rule in STEPS
    truth=int(any(q.label for q in inputs))
    scores={key:dict.fromkeys(FIELDS,0.) for key in limits}
    for q,access in visits(inputs,rule,order):
        stages=q.stages(rule)
        for (unit,limit),out in scores.items():
            elapsed=0
            assert unit in ("queries","seconds") and limit>0
            for ordinal,dt in enumerate(stages):
                if unit=="seconds":
                    prior=ticks(limit)-elapsed
                    p=access.before(prior)
                    done=access.completed(prior-dt)
                    assert p>=done
                    out["over"]+=p-done
                    out["over_s"]+=access.overtime(prior,prior-dt)
                else:
                    p=done=access.count_probability(limit)
                if ordinal==0:
                    out["started"]+=p
                    out["completed"]+=done
                    out["alarms"]+=done*int(q.alarm)
                    out["located"]+=done*int(q.alarm and q.label)
                else:
                    out["repeat_calls"]+=p
                    if ordinal==2:
                        out["verified" if q.label else "cleared"]+=done
                out["seconds"]+=dt*p/NANO
                elapsed+=dt
    for (unit,limit),out in scores.items():
        out["calls"]=out["started"]+out["repeat_calls"]
        out["found"]=out["located"] if rule=="alert" else out["verified"]
        out["miss"]=truth-out["found"]
        out["open"]=out["alarms"]-out["verified"]-out["cleared"]
        assert -1e-9<=out["open"]<=1+1e-9 and out["located"]<=truth+1e-9
        assert out["verified"]<=out["located"]+1e-9 and -1e-9<=out["over"]<=1+1e-9
        if unit=="queries":
            assert out["started"]<=limit+1e-9 and out["over"]==0
            if rule!="alert":
                assert abs(out["open"])<1e-9 and isclose(out["located"],out["verified"],abs_tol=1e-9)
        else:
            assert out["seconds"]<=limit+out["over_s"]+1e-8
        for key,v in out.items():
            if abs(v-round(v))<1.e-11:
                out[key]=float(round(v))
    return scores
