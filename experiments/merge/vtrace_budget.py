"""Budget comparisons with fixed representatives and repeated actual calls."""
from math import comb

from .design import read
from .graph_report import ROOT,by
from .stats import write_csv
from .vtrace_design import BUDGETS,STRATEGIES,priorities

MESSAGES=("positive","negative","unknown")
SUMS=("positive","negative","unknown","joint","alarm","miss","unnecessary",
      "unclear","unverified","alarm_hit","reachable","screenable",
      "represented","total","attempts","incomplete","cost","status_loss","prior_risk")


def random_success(n,h,k):
    assert 0<=h<=n and 0<=k<=n
    return (comb(n,k)-comb(n-h,k))/comb(n,k)


def entries(menu):
    keys=("pr","project","op","dtype","phase","gate")
    for values,group in sorted(by(menu,keys).items()):
        q=dict(zip(keys,values))
        allrows=sorted(group,key=lambda z:int(z["site"]))
        trial=[z for z in allrows if int(z["example"])]
        n=len(trial)
        chosen={int(t["site"]):t for t in trial}
        assert len(chosen)==n and sum(int(t["frequency"]) for t in trial)==len(group)
        order=priorities(int(q["pr"]),q["dtype"])
        assert all(set(s)==set(chosen) for s in order.values())
        positive=any(t["label"]=="loss" for t in allrows)
        negative=not positive and all(int(t["stable"]) for t in allrows)
        unknown=not positive and not negative
        eligible=any(t["label"]=="loss" for t in trial)
        screenable=any(int(t["joint"]) for t in trial)
        status_loss=positive and not eligible
        prior=allrows[0]
        for method in STRATEGIES:
            for k in BUDGETS:
                if method=="uniform":
                    slots=""
                    def hit(f):
                        return random_success(n,sum(f(t) for t in trial),k)
                    def total(f):
                        return sum(f(t) for t in trial)*k/n
                else:
                    taken=order[method][:k]
                    assert len(set(taken))==k
                    slots="|".join(map(str,taken))
                    def hit(f):
                        return int(any(f(chosen[i]) for i in taken))
                    def total(f):
                        return sum(f(chosen[i]) for i in taken)
                joint=hit(lambda t:int(t["joint"]))
                alarm=hit(lambda t:int(t["alarm"]))
                assert 0<=joint<=alarm<=1 and (not joint or positive)
                yield dict(**q,policy=method,budget=k,slots=slots,candidates=n,
                           positive=int(positive),negative=int(negative),unknown=int(unknown),
                           joint=joint,alarm=alarm,miss=int(positive)-joint,unverified=alarm-joint,
                           unnecessary=alarm*negative,unclear=alarm*unknown,alarm_hit=alarm*positive,
                           reachable=int(eligible),screenable=int(screenable),status_loss=int(status_loss),
                           represented=total(lambda t:int(t["frequency"])),total=len(group),
                           incomplete=total(lambda t:not int(t["stable"])),
                           attempts=k,cost=total(lambda t:float(t["time0"] or 0)),
                           prior_complete=prior["prior_complete"],prior_harm=prior["prior_harm"],
                           prior_risk=int(positive and prior["prior_harm"]=="1"))


def totals(items):
    for (phase,policy,k),group in sorted(by(items,("phase","policy","budget")).items()):
        assert len(group)==34
        for key,cond in (("all",lambda t:True),("gate",lambda t:t["gate"]=="1"),
                         ("outside",lambda t:t["gate"]=="0"),("f16",lambda t:t["dtype"]=="f16"),
                         ("f32",lambda t:t["dtype"]=="f32")):
            sample=[t for t in group if cond(t)]
            sums={s:sum(v[s] for v in sample) for s in SUMS}
            assert len(sample)==sum(sums[m] for m in MESSAGES)
            assert sums["positive"]>=sums["reachable"]>=sums["screenable"]>=sums["joint"]-1e-9
            yield dict(phase=phase,policy=policy,budget=k,subset=key,n=len(sample),
                       prs=len({t["pr"] for t in sample}),**sums)


def transport(rows):
    # PR-level outcomes, counting both precisions together.
    sample=[t for t in rows if t["input"]=="real" and t["batch"]=="1" and t["dtype"]=="all"]
    for k,group in sorted(by(sample,("phase","menu")).items()):
        assert len(group)==17
        for gate in ("all","gate","outside"):
            q=[x for x in group if gate=="all" or int(x["gate"])==int(gate=="gate")]
            classes=lambda t:("unknown" if t["prior_complete"]!="1" else
                              "positive" if t["prior_harm"]=="1" else "negative")
            for s in MESSAGES:
                for m in MESSAGES:
                    subset=[t for t in q if classes(t)==s and t["truth"]==m]
                    yield dict(phase=k[0],menu=k[1],subset=gate,prior=s,actual=m,n=len(subset),total=len(q),
                               ids="|".join(t["pr"] for t in subset))


def main(dest=ROOT):
    rows=[t for t in read(dest/"vtrace_cases.csv") if t["batch"]=="1" and t["input"]=="real"]
    items=list(entries(rows))
    assert len(items)==34*2*len(BUDGETS)*len(STRATEGIES)
    group=list(totals(items))
    table=list(transport(read(dest/"vtrace_changes.csv")))
    for suffix,data in dict(budget=items,policy=group,transport=table).items():
        write_csv(dest/f"vtrace_{suffix}.csv",data)
    print(len(items),"testing budgets",len(group),"comparisons",len(table),"transfer cells")


if __name__=="__main__":
    main()
