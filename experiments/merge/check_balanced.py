"""Read archived holdouts, then check random budgets by survival of successive prefixes.

Combine with check_neighbors.py, which verifies the fresh test outcomes.
Use only Python's standard library. This script imports that checker's
independent raw paired-block parser, never the analysis module.
"""
from collections import Counter, defaultdict
import csv
from fractions import Fraction as F
import gzip
from itertools import product
import json
from math import comb,isclose,prod
from pathlib import Path
import runpy

HERE=Path(__file__).resolve().parent
RAW=HERE/"results"
READER=runpy.run_path(str(HERE/"check_neighbors.py"))
MEASURES=("coverage","alarm","located","unconfirmed","tests")
PANELS={"later":9,"framework":8}
RULES=("loss","plus2","joint_loss")


def read(name):
    with (RAW/"tables"/(name+".csv")).open() as src:
        return list(csv.DictReader(src))


def near(x,y):
    assert isclose(float(x),float(y),rel_tol=1e-12,abs_tol=1e-15),(x,y)


def original():
    supplied={(q["pr"],q["index"]):q for q in read("balanced_held")}
    history={(q["pr"],q["index"]):q for q in read("augment_inputs") if q["public"]=="0"}
    assert len(supplied)==272 and set(supplied)==set(history)
    logs=defaultdict(dict)
    frame={"ggml":"I","ort":"J","aten":"K","lanes":"L","framework":"FW"}
    for project,f in frame.items():
        for file in sorted((RAW/project).glob("*.jsonl.gz")):
            with gzip.open(file) as src:
                for line in src:
                    t=json.loads(line)
                    if t["kind"]!="time" or t["phase"]!=("direct" if f=="I" else "graph"):
                        continue
                    k=str(t["pr"]),str(t["index"])
                    if k not in supplied:
                        continue
                    assert supplied[k]["frame"]==f and t["run"] not in logs[k]
                    logs[k][t["run"]]=READER["measure"](t)
    held=defaultdict(list)
    assert set(logs)==set(supplied)
    for k,seq in logs.items():
        assert set(seq)=={0,1,2}
        d=READER["decide"]([seq[i] for i in range(3)])
        for field in (*RULES,"alarm","stable","valid"):
            assert int(supplied[k][field])==d[field]
        assert history[k]["alarm"]==supplied[k]["original_alarm"]
        assert history[k]["loss"]==supplied[k]["original_loss"]
        assert history[k]["sample"]==supplied[k]["sample"]
        for r in (1,2):
            for ref in ("old","aa"):
                u,v=seq[r][ref,"new"]
                for j,x in (("lo",u[10]),("low",u[2]),("dlo",v[10]/1e6)):
                    near(supplied[k][f"{ref}{r}_{j}"],x)
        held[k[0]].append(d)
    assert len(held)==17 and all(len(g)==16 for g in held.values())
    return held


def fresh():
    extra=defaultdict(list)
    observed={(t["pr"],t["index"]):t for t in read("balanced_overlap")}
    assert len(observed)==13
    for t in read("neighbors_inputs"):
        if t["primary"]!="1": continue
        if t["overlap"] in ("held","other"):
            assert t==observed.pop((t["pr"],t["index"]))
        elif t["overlap"]=="new":
            assert not t["prior_index"]
            extra[t["pr"]].append(t)
        else:
            assert t["overlap"]=="public"
    assert not observed and sum(map(len,extra.values()))==2271
    return extra


def census(a,rule):
    return Counter(n=len(a),w=sum(int(q["alarm"]) for q in a),d=sum(int(q[rule]) for q in a),
                   b=sum(int(q["alarm"])*int(q[rule]) for q in a))


def survive(a,n,what):
    return F(comb(a["n"]-a[what],n),comb(a["n"],n))


def prefixes(x,y,h,e):
    # Conditional hazards instead of first choosing the counts of alarms.
    k=h+e
    no_loss=survive(x,h,"d")*survive(y,e,"d")
    cost=alarm=located=F()
    for j in range(k):
        for a in range(max(0,j-e),min(h,j)+1):
            b=j-a
            reach=F(comb(h,a)*comb(e,b),comb(k,j))*survive(x,a,"w")*survive(y,b,"w")
            cost+=reach
            for pool,n,target in ((x,a,h),(y,b,e)):
                if target>n:
                    next_mass=reach*F(target-n,k-j)/(pool["n"]-n)
                    alarm+=next_mass*pool["w"]
                    located+=next_mass*pool["b"]
    assert 1-alarm==survive(x,h,"w")*survive(y,e,"w")
    return dict(coverage=1-no_loss,tests=cost,located=located,alarm=alarm,unconfirmed=alarm-located)


def main():
    assert __debug__
    held=original()
    candidates=fresh()
    assert set(held)==set(candidates)
    records=read("balanced_changes")
    samples={r["pr"]:r["sample"] for r in read("augment_panels")}
    assert Counter(samples.values())==PANELS
    results=defaultdict(dict)
    for r in records:
        p=r["pr"]
        assert r["sample"]==samples[p]
        k=int(r["budget"])
        method=r["design"]
        h={"held":k,"half":k//2,"edited":0}[method]
        assert (int(r["from_held"]),int(r["from_edited"]))==(h,k-h)
        assert k in (2,4,8,16) and r["rule"] in RULES
        x,y=(census(pool[p],r["rule"]) for pool in (held,candidates))
        for dataset,group in (("held",x),("edited",y)):
            for field,key in zip(("inputs","alarm","loss","both"),"nwdb",strict=True):
                assert int(r[dataset+"_"+field])==group[key]
        stats=prefixes(x,y,h,k-h)
        for m in MEASURES: near(stats[m],r[m])
        key=samples[p],str(k),method,r["rule"]
        assert p not in results[key]
        results[key][p]=stats
    assert len(records)==612 and len(results)==72
    mass={(t["sample"],t["budget"],t["design"],t["rule"],t["metric"],int(t["changes"])):t
          for t in read("balanced_mass")}
    assert len(mass)==1368
    for row in read("balanced_summary"):
        key=row["sample"],row["budget"],row["design"],row["rule"]
        group=results.pop(key)
        n=PANELS[key[0]]
        assert len(group)==n
        for metric in MEASURES: near(row[metric],sum(d[metric] for d in group.values()))
        for metric in ("coverage","located"):
            probs=[v[metric] for v in group.values()]
            distribution=Counter()
            for outcomes in product((0,1),repeat=n):
                distribution[sum(outcomes)]+=prod(v if a else 1-v for a,v in zip(outcomes,probs,strict=True))
            for j in range(n+1):
                q=mass.pop((*key,metric,j))
                near(q["mass"],distribution[j])
                near(q["at_least"],sum(distribution[v] for v in range(j,n+1)))
    assert not mass and not results
    print("Verified allocation of 2, 4, 8, 16 tests. Re-read 272 holdouts. Checked 612 decisions and 1,368 masses.")


if __name__=="__main__":
    main()
