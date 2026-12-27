"""Independent finite-list check of the ordinary I–M result after recheck.py.

Standard library only. Build every combination directly and certify each
randomized threshold upper bound using a supporting line. No study imports.
"""
from collections import defaultdict
import csv
from fractions import Fraction
from itertools import combinations, groupby
from math import comb, prod
from operator import itemgetter
from pathlib import Path


def load(name):
    path = Path(__file__).resolve().parent / "results" / "tables" / (name+".csv")
    with path.open() as f:
        return list(csv.DictReader(f))


def steps(scores):
    """Attainable rejections, grouped by product and keeping ties together."""
    a = b = 0
    yield a,b
    for _,ties in groupby(sorted(scores,reverse=True),key=itemgetter(0)):
        for _,harm in ties:
            a += int(not harm)
            b += int(harm)
        yield a,b


def certificate(points,record,cut,hits,mass):
    """Show both attainability and optimality at this exact cap.

    For any nonnegative slope, a line above every deterministic point
    lies above their mixtures. Check that some such line passes through
    the reported intersection, and that the mixture attains it.
    """
    a,b,c,d,n,m = (int(record[q]) for q in ("left_other","left_harm","right_other","right_harm",
                                           "right_n","right_d"))
    assert (a,b) in points and (c,d) in points and 0 <= n <= m and m>0
    assert a*(m-n)+c*n == m*cut
    height = b*(m-n)+d*n
    best = 0
    # Feasible supporting slopes represented as numerator, positive denominator.
    lower, upper = (0,1), None
    for x,y in points:
        if x<=cut:
            best=max(best,y)
        if x==cut:
            assert y*m<=height
        elif x>cut:
            t=(y*m-height,x-cut)
            if t[0]*lower[1] > t[1]*lower[0]:
                lower=t
        else:
            t=(height-y*m,cut-x)
            if upper is None or t[0]*upper[1]<t[1]*upper[0]:
                upper=t
    assert upper is None or lower[0]*upper[1] <= lower[1]*upper[0]
    assert int(record["cap"])==cut and int(record["fixed_count"])==best
    for key,expected in (("upper", Fraction(height,m)), ("blocked",hits), ("other_blocked",cut),
                         ("gap",hits-Fraction(height,m)), ("threshold",best)):
        assert float(record[key]) == float(expected/mass), (record,key,expected)


def verify():
    assert __debug__
    by_url = defaultdict(list)
    for t in load("workload_index"):
        if t["in_denominator"]=="1" and t["frame"] in "IJKLM":
            by_url[t["url"]].append((float(t["ratio0"]),t["confirmed"]=="1"))
    assert len(by_url)==39 and all(len(v)==16 for v in by_url.values())
    # A common binary scale makes scoring and ordering exact for these numbers.
    scale=2**80
    for cases in by_url.values():
        for z,_ in cases:
            assert int(z*scale)==Fraction(z)*scale
    info={(int(t["k"]),t["rule"]):t for t in load("width_summary")
          if t["scope"]=="later" and t["method"]=="ordinary"}
    bounds={(int(t["k"]),t["rule"]):t for t in load("width_bounds") if t["method"]=="ordinary"}
    assert len(info)==len(bounds)==48
    for k in range(1,17):
        mass=comb(16,k)
        budget=(10*scale)**k
        stats={r:[0]*5 for r in ("mean","maximum","mean_guard")}
        scores=[]
        for pool in by_url.values():
            harm=any(h for _,h in pool)
            for sample in combinations(pool,k):
                price=prod(int(x*scale) for x,_ in sample)
                scores.append((price,harm))
                mean=price*11**k<=budget
                quiet=not any(x>1.20 for x,_ in sample)
                if harm:
                    part=2
                    if any(h for _,h in sample):
                        part=4 if any(h and x>1.20 for x,h in sample) else 3
                for v,ok in zip(stats.values(),(mean,quiet,mean and quiet)):
                    if not ok:
                        v[int(harm)]+=1
                    elif harm:
                        v[part]+=1
        assert len(scores)==39*mass
        curve=list(steps(scores))
        for rule,observed in stats.items():
            row=info[k,rule]
            assert observed==[int(row[key+"_count"])
                              for key in ("other_blocked","blocked","unselected","silent","visible")]
            certificate(curve,bounds[k,rule],observed[0],observed[1],mass)
        if k in (2,8,16):
            print("k", k, "mean misses", sum(stats["mean"][2:])/mass, "visible", stats["mean"][-1]/mass,
                  "guarded misses", sum(stats["mean_guard"][2:])/mass)
    print("Verified 39 × 65,535 nonempty subsets and all 48 ordinary threshold bounds.")


if __name__=="__main__":
    verify()
