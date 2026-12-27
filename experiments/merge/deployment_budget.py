"""Equal-count deployment selection, with analytic uniform draws inside ties."""
from collections import Counter
from fractions import Fraction
from math import comb, prod

from .build import RESULTS
from .deployment_sizes import catalog
from .design import read
from .graph_report import ROOT, by
from .stats import write_csv

POLICIES = ("uniform","minimum","maximum","extremes","frequency","exposure")
BUDGETS = (1,2,3,5,"all")
METHODS = ("local20","local20us","local_band","single_site","complete")
LABELS = ("faster","inside","slower","unresolved","invalid","unstable")
METRICS = ("selected","touched","bypass","targets","adverse","slots","covered","located",
           "miss_coverage","miss_signal","warn","picked_adverse","picked_invalid","picked_unstable",
           *("warn_"+k for k in LABELS))


def plan(cases, policy, budget):
    """Rows need only counts and shape proxies. Do not read either timing or outcome."""
    assert policy in POLICIES and cases
    assert all(t["sites"]>0 and t["volume"]>0 for t in cases)
    k = len(cases) if budget=="all" else min(len(cases),budget)
    assert k>=1
    def score(t):
        if policy=="uniform":
            return 0
        if policy=="frequency":
            return -t["sites"]
        if policy=="exposure":
            return -t["exposure"]
        return -t["volume"] if policy=="maximum" else t["volume"]
    blocks = {}
    for t in cases:
        blocks.setdefault(score(t),[]).append(t["key"])
    scores = sorted(blocks)
    take = Counter()
    low,high = 0,len(scores)-1
    for j in range(k):
        top = policy=="extremes" and j%2
        s = scores[high if top else low]
        take[s]+=1
        if take[s]==len(blocks[s]):
            if top:
                high-=1
            else:
                low+=1
    assert sum(take.values())==k
    assert all(0<=take[s]<=len(blocks[s]) for s in scores)
    return [(take[s],tuple(sorted(blocks[s]))) for s in scores]


def inclusion(blocks):
    return {key:Fraction(n,len(ids)) for n,ids in blocks for key in ids}


def any_target(blocks,targets):
    """Exact probability of at least one target selection, no replacement."""
    def miss(count,ids):
        m=sum(key in targets for key in ids)
        return Fraction(comb(len(ids)-m,count),comb(len(ids),count))
    return 1-prod(miss(n,ids) for n,ids in blocks if n)


def distribution(ps):
    # Independent permutations across PRs only. Exact counts for a fixed review list.
    pmf=[Fraction(1)]
    for p in ps:
        assert 0<=p<=1
        pmf=[(1-p)*l+p*r for l,r in zip([*pmf,0],[0,*pmf],strict=True)]
    assert sum(pmf)==1
    def quantile(threshold):
        total=0
        for i,p in enumerate(pmf):
            total+=p
            if total>=threshold:
                return i
        raise AssertionError
    return dict(q025=quantile(Fraction(1,40)),q975=quantile(Fraction(39,40)),
                pmf="|".join(str(float(t)) for t in pmf))


def measure(blocks,signals,method,bypassed):
    """One fixed URL and operating point. Invalid settings still use a slot."""
    weights = inclusion(blocks)
    assert set(weights)==set(signals)
    labels = {i:t["label"] for i,t in signals.items()}
    assert set(labels.values())<=set(LABELS)
    slow = {i for i,z in labels.items() if z=="slower"}
    warned = {i for i,t in signals.items() if int(t[method])}
    covered = any_target(blocks,slow)
    located = any_target(blocks,slow & warned)
    assert 0<=located<=covered<=bool(slow)
    def num(ids):
        return sum((weights[i] for i in ids),Fraction(0))
    at = {z:{i for i in labels if labels[i]==z} for z in LABELS}
    selected = int(sum(weights.values()))
    assert selected==sum(weights.values())
    w = {"warn_"+z:num(at[z]&warned) for z in LABELS}
    assert sum(w.values())==num(warned)
    return dict(selected=len(signals)+bypassed,touched=len(signals),bypass=bypassed,
                targets=int(bool(slow)),adverse=len(slow),slots=selected,
                covered=covered,located=located,miss_coverage=int(bool(slow))-covered,
                miss_signal=covered-located,warn=num(warned),picked_adverse=num(slow),
                picked_invalid=num(at["invalid"]),picked_unstable=num(at["unstable"]),**w)


def one_pr(cases, signals, assigned):
    terms = cases[0]
    panel, pr = terms["panel"],terms["pr"]
    values = [q for q in cases if q["sites"]]
    bypassed = len(cases)-len(values)
    assert values
    linked = {}
    for rule in ("primary","double"):
        linked[rule]={}
        for c in cases:
            t=signals[rule,c["key"]]
            assert (t["panel"],int(t["pr"]),t["study"],t["model"],int(t["sites"]))==(
                panel,pr,c["study"],c["model"],c["sites"])
            assert (c["sites"]==0)==(t["label"]=="bypass")
            if c["sites"]:
                linked[rule][c["key"]]=t
    (url,admitted),={(t["url"],int(t["admitted"])) for v in linked.values() for t in v.values()}
    for budget in BUDGETS:
        for policy in POLICIES:
            blocks=plan(values,policy,budget)
            tag=dict(panel=panel,pr=pr,url=url,admitted=admitted,policy=policy,budget=budget)
            for n,ids in blocks:
                for key in ids:
                    assigned.append(dict(**tag,key=key,group=len(ids),taken=n,probability=n/len(ids)))
            for rule in linked:
                for method in METHODS:
                    yield dict(**tag,rule=rule,method=method,
                               **measure(blocks,linked[rule],method,bypassed))


def aggregate(rows):
    keys=("panel","rule","method","budget","policy")
    for key,group in by(rows,keys).items():
        assert len(group)==len({t["url"] for t in group})==(12 if key[0]=="first" else 8)
        for gate in ("admitted","all"):
            keep=[t for t in group if gate=="all" or t["admitted"]]
            count={k:sum(t[k] for t in keep) for k in METRICS}
            assert count["targets"]==count["located"]+count["miss_coverage"]+count["miss_signal"]
            assert count["located"]<=count["warn_slower"]<=count["picked_adverse"]<=count["slots"]
            yield dict(**dict(zip(keys,key)),gate=gate,prs=len(keep),**count,
                       **distribution([t["located"] for t in keep]))


def clean(rows):
    return [{k:float(v) if isinstance(v,Fraction) else v for k,v in t.items()} for t in rows]


def analyze(cases,observed):
    links={(t["rule"],t["key"]):t for t in observed}
    assert len(links)==len(observed)==2*len(cases)
    assigning=[]
    reviews=[]
    for _,group in by(cases,("panel","pr")).items():
        reviews.extend(one_pr(group,links,assigning))
    assert len(assigning)==sum(t["sites"]>0 for t in cases)*len(BUDGETS)*len(POLICIES)
    assert len(reviews)==20*len(BUDGETS)*len(POLICIES)*len(METHODS)*2
    totals=list(aggregate(reviews))
    for _,group in by([x for x in totals if x["budget"]=="all"],("panel","rule","method","gate")).items():
        assert len({tuple(t[v] for v in METRICS) for t in group})==1
    return dict(inputs=cases,selection=assigning,prs=clean(reviews),summary=clean(totals))


def main(root=RESULTS,dest=ROOT):
    views=analyze(catalog(root,dest),read(dest/"deployment_warning_settings.csv"))
    for name,rows in views.items():
        key="deployment_budget_"+name
        write_csv(dest/(key+".csv"),rows)
        print(key,len(rows))


if __name__=="__main__":
    main()
