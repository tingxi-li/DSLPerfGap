"""Finite menu coverage and the chance that every chosen workload improves."""
from argparse import ArgumentParser
from collections import defaultdict
from math import comb,isclose

from .analyze import DEFAULT,subsets
from .design import read
from .policies import FIXED,COUNTS
from .stats import write_csv


def partition(n,g,h,k):
    assert 1<=k<=n and 0<=g and 0<=h and g+h<=n
    denominator=comb(n,k)
    win=comb(g,k)
    clean=comb(n-h,k)
    return win/denominator,(clean-win)/denominator,(denominator-clean)/denominator


def pdf(weights):
    """Exact count law up to roundoff in the finite-menu probabilities."""
    mass=[1.]
    for p in weights:
        assert 0<=p<=1
        out=[0.]*(len(mass)+1)
        for j,z in enumerate(mass):
            out[j]+=z*(1-p)
            out[j+1]+=z*p
        mass=out
    assert isclose(sum(mass),1.) and isclose(sum(i*x for i,x in enumerate(mass)),sum(weights))
    return mass


def assess(pr,rows):
    n=len(rows)
    assert n==int(pr["n_held"]) and n
    assert all(x["valid"]=="1" and x["dev"]=="0" for x in rows)
    g,h=[sum(int(z[k]) for z in rows) for k in ("certified_gain","harmed")]
    assert int(pr["harm"])==int(h>0)
    for budget in (*COUNTS,"all"):
        k=n if budget=="all" else min(n,budget)
        for method in ("uniform",*FIXED):
            if method=="uniform":
                a,b,c=partition(n,g,h,k)
            else:
                selected=sorted(rows,key=lambda x:int(x[method]))[:k]
                a=float(all(int(x["certified_gain"]) for x in selected))
                c=float(any(int(x["harmed"]) for x in selected))
                b=float(1-a-c)
            assert b>=0 and isclose(a+b+c,1.)
            if k==n:
                assert a==int(g==n) and c==int(h>0)
            yield dict(study=pr["study"],id=pr["id"],url=pr["url"],pr=pr["pr"],budget=budget,
                       policy=method,n=n,k=k,fewer=int(k!=budget and budget!="all"),
                       gains=g,harms=h,full_win=int(g==n),full_harm=int(h>0),
                       win=a,other=b,harm=c,extra_wins=a*(g!=n),hidden_win=a*(h>0),
                       hidden_other=b*(h>0),miss=(1-c)*(h>0))


def summary(records):
    keys=("k","fewer","full_win","full_harm","win","other","harm","extra_wins","hidden_win","hidden_other","miss")
    for name,collection in subsets(records):
        for minimum in (1,5):
            groups=defaultdict(list)
            for q in collection:
                if q["n"]>=minimum:
                    groups[q["budget"],q["policy"]].append(q)
            for (budget,method),items in groups.items():
                count=len(items)
                assert count==len({c["url"] for c in items})
                row=dict(subset=name,minimum=minimum,budget=budget,policy=method,changes=count)
                row.update({k:sum(r[k] for r in items) for k in keys})
                assert isclose(row["harm"]+row["miss"],row["full_harm"])
                assert isclose(row["hidden_win"]+row["hidden_other"],row["miss"])
                assert isclose(row["win"]+row["other"]+row["harm"],count)
                assert isclose(row["win"],row["full_win"]+row["extra_wins"])
                for k in ("hidden_win","miss","extra_wins"):
                    masses=pdf([r[k] for r in items])
                    row[k+"_some"]=1-masses[0]
                yield row


def report(dest=DEFAULT):
    index=defaultdict(list)
    for pair in read(dest/"pairs.csv"):
        if pair["dev"]=="0":
            index[pair["study"],pair["id"]].append(pair)
    table=[]
    for pr in read(dest/"prs.csv"):
        if pr["primary"]!="1":
            continue
        for row in assess(pr,index[pr["study"],pr["id"]]):
            table.append(dict(row,series=pr["series"],scope=pr["scope"],source=pr["source"]))
    groups=list(summary(table))
    if (dest/"budget_bounds.csv").is_file():
        reference={(r["subset"],r["k"],r["policy"]):r for r in read(dest/"budget_bounds.csv")}
        for x in groups:
            key=x["subset"],str(x["budget"]),x["policy"]
            if x["minimum"]==1 and x["budget"]!="all" and key in reference:
                assert isclose(x["harm"],float(reference[key]["coverage"])),(x,reference[key])
    write_csv(dest/"opportunity_prs.csv",table)
    write_csv(dest/"opportunity.csv",groups)
    print(len(groups),"menu comparisons")


if __name__=="__main__":
    cli=ArgumentParser()
    cli.add_argument("--replica",action="store_true")
    report(DEFAULT/"replication" if cli.parse_args().replica else DEFAULT)
