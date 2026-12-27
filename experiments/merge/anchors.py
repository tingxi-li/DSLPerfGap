"""Choice of developer input on the published-size panels. See ANCHORS.md."""
from collections import Counter
from itertools import combinations
from math import comb,isclose

from .design import read
from .opportunities import pdf
from .review_report import ROOT,gate,group,load,reconstruct
from .stats import write_csv

COUNTS=(1,2,3,5,"all")
CUTS=(1.10,1.25,1.50,2.00)


def score(rows):
    runs=[gate([q["ratio"+str(r)] for q in rows]) for r in range(3)]
    report=rows[0]["report"]
    assert all(q["report"].keys()==report.keys() for q in rows)
    other=[gate([1/q["report"][d] for q in rows]) for d in sorted(report)]
    t=dict(first=runs[0]["speed"],worst=runs[0]["worst"],minimum=min(z["speed"] for z in runs),
           maximum=max(z["worst"] for z in runs))
    if other:
        t.update(published_min=min(z["speed"] for z in other),published_max=max(z["speed"] for z in other),
                 published_passed=min(z["passed"] for z in other))
    return t


def local(t,cut,repeat):
    if repeat:
        return int(t["minimum"]>=cut and t["maximum"]<=1.20)
    return int(t["first"]>=cut and t["worst"]<=1.20)


def estimate(menu,k):
    """Count all subsets once for a given input budget. No pooled case rates."""
    yes=Counter()
    reports=bool(menu[0]["report"])
    n=len(menu)
    total=0
    for items in combinations(menu,k):
        s=score(items)
        total+=1
        for cut in CUTS:
            for repeat in (0,1):
                passed=local(s,cut,repeat)
                yes[cut,repeat,0]+=passed
                if reports:
                    yes[cut,repeat,1]+=passed*s["published_passed"]
    assert total==comb(n,k)>0
    for (cut,repeat,joint),y in sorted(yes.items()):
        assert 0<=y<=total
        yield dict(k=k,count=total,cut=cut,repeat=repeat,joint=joint,pass_count=y,p=y/total,
                   any=int(y>0),all=int(y==total),varies=int(0<y<total))


def collect(dest=ROOT,include="IJKLM"):
    raw=reconstruct(dest,include)
    matched=group(raw["matched"],lambda t:(t["pr"],t["index"]))
    data={f:load(dest,f)[1] for f in include}
    ledger=[]
    single=[]
    outcomes=[]
    for panel in raw["panels"]:
        f,p=panel["frame"],panel["pr"]
        base={k:panel[k] for k in ("frame","pr","op","url","inputs","exact","alternatives","eligible")}
        summary=dict(**base,admitted=panel["admitted"],repeat=panel["repeated"])
        ledger.append(summary)
        if not panel["eligible"]:
            continue
        inputs=sorted([t for t in data[f][p] if (p,int(t["index"])) in matched],key=lambda t:int(t["index"]))
        assert len(inputs)==panel["inputs"]
        base.update(harm=int(panel["held_harmed"]>0),held=panel["held_harmed"],plus2=panel["held_plus2"],
                    inside=sum(int(z["harmed"]) for z in inputs))
        menu=[]
        for t in inputs:
            i=int(t["index"])
            g=matched[p,i]
            assert len(g)==len({z["device"] for z in g})==panel["reports"]
            assert all(z["eligible"] and int(z["valid"]) and z["local_harm"]==int(t["harmed"]) for z in g)
            trial=dict(index=i,original=int(t["dev"]),harmed=int(t["harmed"]),
                       report={z["device"]:z["published"] for z in g} if panel["exact"] else {},
                       **{k:float(t[k]) for k in ("ratio0","ratio1","ratio2")})
            menu.append(trial)
            s=score([trial])
            single.append(dict(**base,**{k:v for k,v in trial.items() if k!="report"},**s,
                               passed=local(s,1.10,0),repeated=local(s,1.10,1)))
        dev,=[t for t in menu if t["original"]]
        chosen,full=score([dev]),score(menu)
        for t,a,r in [(chosen,"anchor_admitted","anchor_repeated"),(full,"admitted","repeated")]:
            assert local(t,1.10,0)==panel[a] and local(t,1.10,1)==panel[r]
        if base["exact"]:
            assert full["published_passed"]==panel["reported_pass"]
            assert isclose(full["published_min"],panel["reported_min"])
        summary.update(base)
        summary.update(anchor=panel["anchor_admitted"],anchor_repeat=panel["anchor_repeated"],
                       public_pass=panel.get("reported_pass"),low=min(1/z["ratio0"] for z in menu),
                       high=max(1/z["ratio0"] for z in menu))
        cached={}
        for budget in COUNTS:
            k=len(menu) if budget=="all" else min(budget,len(menu))
            if k not in cached:
                cached[k]=list(estimate(menu,k))
            for z in cached[k]:
                def passes(t):
                    return local(t,z["cut"],z["repeat"])*(t.get("published_passed",1) if z["joint"] else 1)
                if k==len(menu):
                    assert z["p"]==passes(full)
                if k==1:
                    assert z["all"]<=passes(chosen)<=z["any"]
                outcomes.append(dict(**base,budget=budget,**z,chosen=passes(chosen),full=passes(full)))
    assert len(matched)==sum(t["inputs"] for t in ledger)
    return ledger,single,outcomes


def summarize(outcomes):
    rows=[]
    masses=[]
    def grouping(v):
        return COUNTS.index(v["budget"]),v["cut"],v["repeat"],v["joint"]
    for dims,table in group(outcomes,grouping).items():
        for name,cohort in (("eligible",table),("exact",[z for z in table if z["exact"]]),
                            ("aligned",[z for z in table if z["exact"] and not z["alternatives"]])):
            if (name=="eligible" and dims[3]) or not cohort:
                continue
            assert len(cohort)==len({a["url"] for a in cohort})
            for which,q in (("admitted",cohort),("confirmed",[a for a in cohort if a["harm"]]),
                            ("plus2",[a for a in cohort if a["plus2"]])):
                key=dict(sample=name,budget=table[0]["budget"],cut=dims[1],repeat=dims[2],joint=dims[3],
                         outcome=which)
                weights=pdf([a["p"] for a in q])
                for n,p in enumerate(weights):
                    masses.append(dict(**key,n=n,p=p))
                d=dict(denominator=len(q),minimum=sum(z["all"] for z in q),maximum=sum(z["any"] for z in q),
                       varies=sum(z["varies"] for z in q),mean=sum(z["p"] for z in q),
                       chosen=sum(z["chosen"] for z in q),full=sum(z["full"] for z in q))
                assert d["minimum"]<=d["mean"]+1e-10 and d["maximum"]>=d["mean"]-1e-10
                assert d["maximum"]-d["minimum"]==d["varies"]
                rows.append(dict(**key,**d))
    return rows,masses


def main(dest=ROOT):
    panels,inputs,cases=collect(dest)
    assert len(panels)==16 and sum(v["inputs"] for v in panels)==137
    prev={t["url"]:t for t in read(dest/"review_panels.csv")}
    for v in panels:
        assert prev[v["url"]]["admitted"]==str(v["admitted"])
    counts,mass=summarize(cases)
    for k,v in (("panels",panels),("inputs",inputs),("choices",cases),("counts",counts),("probability",mass)):
        write_csv(dest/f"anchors_{k}.csv",v)
        print(k,len(v))


if __name__=="__main__":
    main()
