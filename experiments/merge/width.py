"""Paired finite-list comparisons of coverage and aggregation. See WIDTH.md."""
from collections import defaultdict
from fractions import Fraction
from itertools import groupby
from math import comb, isfinite
from operator import itemgetter

import numpy as np

from .build import RESULTS
from .design import read
from .stats import write_csv

METHODS = ("ordinary", "joint", "both")
CHECKS = ("mean", "maximum", "mean_guard")
PARTS = ("blocked", "other_blocked", "unselected", "silent", "visible", "missed")
CHANGES = ("reopen", "close", "visible_reopen")
N = 16


def products(ratios, unit):
    """Use a common scale for products across PRs, indexed by subset bitmask."""
    scores = [1]
    for r in ratios:
        num, den = r.as_integer_ratio()
        assert 0 < r and isfinite(r) and unit % den == 0
        x = 11 * num * (unit // den)
        scores.extend([s*x for s in scores])
    return scores


def masks(n):
    """Successive budgets are prefixes of the same ordering."""
    ids = np.arange(1 << n, dtype=np.int32)
    sizes = np.array([i.bit_count() for i in range(1 << n)], dtype=np.int32)
    return ids, sizes, [(ids & (1 << i)) == 0 for i in range(n)]


def totals(size, keep):
    return np.bincount(size[keep], minlength=N+1)


def transitions(meta, accept, visible):
    """Among equal-mass one-row extensions, count both types of decision flips."""
    ids, sizes, unused = meta
    counts = {key: np.zeros(len(unused)+1, dtype=np.int64) for key in CHANGES}
    for i, available in enumerate(unused):
        after = accept[ids | (1 << i)]
        restored = available & ~accept & after
        for key, filt in zip(CHANGES, (restored, available & accept & ~after, restored & visible)):
            counts[key] += np.bincount(sizes[filt], minlength=len(unused)+1)
    return counts


def events(size, rule, harm, included, triggered):
    """A rejection need not locate the responsible input."""
    zeros = np.zeros(N+1, dtype=np.int64)
    miss = rule if harm else np.zeros_like(rule)
    return dict(blocked=totals(size, ~rule) if harm else zeros,
                other_blocked=zeros if harm else totals(size, ~rule),
                unselected=totals(size, miss & ~included),
                silent=totals(size, miss & included & ~triggered),
                visible=totals(size, miss & triggered), missed=totals(size, miss))


def bits(values):
    return sum(int(b) << i for i, b in enumerate(values))


def decision(table, meta, numbers, unit, scores, summary):
    """Match each column of outcomes to the same screen rows."""
    rows, examples = [], []
    ids, sizes, _ = meta
    ref = table["ordinary"]
    tags = {key: summary[key] for key in ("frame","identifier","pr","url","op")}
    tags["public"] = int(summary["public"])
    alert = bits(r > 1.20 for r in numbers)
    mean = np.array([x <= (10*unit)**i.bit_count() for i,x in enumerate(scores)])
    clear = (ids & alert) == 0
    rules = dict(mean=mean, maximum=clear, mean_guard=mean & clear)
    assert all(int(rule[-1])==int(summary[key]) for key,rule in rules.items())
    labels = []
    for method in METHODS:
        cases = table[method]
        assert [t["index"] for t in cases]==[t["index"] for t in ref]
        assert [float(t["ratio0"]) for t in cases]==numbers
        bad = bits(t["ceiling"]=="contradicted" for t in cases)
        labels.append(bad)
        selected = (ids & bad) != 0
        exposed = (ids & bad & alert) != 0
        flows = transitions(meta, mean, exposed)
        for code, test in rules.items():
            counts = events(sizes, test, bool(bad), selected, exposed)
            for k in range(1,N+1):
                m = comb(N,k)
                y = {j: int(v[k]) for j,v in counts.items()}
                assert y["missed"] == y["unselected"]+y["silent"]+y["visible"]
                assert y["missed"] + y["blocked"] == int(bool(bad))*m
                assert y["other_blocked"] <= int(not bad)*m
                assert not y["visible"] or code=="mean"
                if code=="mean":
                    y.update({j: int(v[k]) for j,v in flows.items()})
                    assert 0<=y["visible_reopen"]<=y["reopen"]<=m*(N-k)
                rows.append(dict(**tags, method=method, rule=code, k=k, denom=m, extensions=m*(N-k),
                                 harm=int(bool(bad)), losses=bad.bit_count(), **y))
        before = len(examples)
        for i,a in enumerate(ref):
            if not exposed[1 << i]:
                continue
            assert not mean[1 << i]
            for j,b in enumerate(ref):
                if i!=j and mean[(1 << i) | (1 << j)]:
                    examples.append(dict(**tags, method=method, warning=a["index"], extra=b["index"],
                                         cost=numbers[i], extra_cost=numbers[j],
                                         pair_speed=(numbers[i]*numbers[j])**(-.5)))
        assert len(examples)-before == flows["visible_reopen"][1]
    assert labels[2] & labels[1] == labels[2] and labels[1] & labels[0] == labels[1]
    return rows, examples, bits(map(bool,labels))


def summarize(group):
    """All selected PRs have identical test-set denominators at a given k."""
    rule = group[0]["rule"]
    n = int(group[0]["k"])
    d = comb(N,n)
    assert len({t["url"] for t in group}) == len(group)
    assert all(t["denom"]==d and t["rule"]==rule and t["k"]==n for t in group)
    h = sum(t["harm"] for t in group)
    r = dict(prs=len(group), harm=h, other=len(group)-h, denom=d, extensions=d*(N-n))
    for j in PARTS + (CHANGES if rule=="mean" and n<N else ()):
        m = r["extensions"] if j in CHANGES else d
        r[j+"_count"] = sum(t[j] for t in group)
        r[j] = r[j+"_count"]/m
    assert r["blocked_count"]+r["missed_count"] == d*h
    return r


def collect(rows):
    cuts = defaultdict(list)
    for t in rows:
        scopes = ["later", t["frame"]] + (["public"] if t["public"] else [])
        for scope in scopes:
            cuts[scope,t["method"],t["rule"],t["k"]].append(t)
    for (scope,method,rule,k),group in cuts.items():
        yield dict(scope=scope, method=method, rule=rule, k=k, **summarize(group))


def frontier(points, caps):
    """Upper hull of a monotone integer sweep, allowing ties and vertical steps."""
    hull = []
    best = {x: 0 for x in set(caps)}
    for x,y in points:
        for cap in best:
            if x <= cap:
                best[cap] = y
        if hull and hull[-1][0] == x:
            assert hull[-1][1] <= y
            hull.pop()
        while len(hull) >= 2:
            (a,b), (c,d) = hull[-2:]
            if (d-b)*(x-c) > (y-d)*(c-a):
                break
            hull.pop()
        hull.append((x,y))
    for cap in best:
        i = next(j for j,p in enumerate(hull) if p[0]>=cap)
        c,d = hull[i]
        a,b = hull[i-1] if c>cap else (c,d)
        assert a<=cap<=c
        mix = Fraction(cap-a,c-a) if c!=a else Fraction(0)
        value = b + mix*(d-b)
        assert value >= best[cap]
        yield cap, (a,b,c,d,mix,value,best[cap])


def points(ordered, bit):
    """One global threshold, preserving all exact ties."""
    x = y = 0
    yield x,y
    for _, group in groupby(ordered, key=itemgetter(0)):
        for _, label in group:
            if label & bit:
                y += 1
            else:
                x += 1
        yield x,y


def oracle(sets, summary):
    for k in range(1,N+1):
        ordered = sets.pop(k)
        ordered.sort(key=itemgetter(0), reverse=True)
        d = comb(N,k)
        assert len(ordered)==39*d
        for j,method in enumerate(METHODS):
            cuts = [r for r in summary if r["scope"]=="later" and r["method"]==method and r["k"]==k]
            assert len(cuts)==len(CHECKS)
            bounds = dict(frontier(points(ordered, 1 << j), (r["other_blocked_count"] for r in cuts)))
            for r in cuts:
                cap = r["other_blocked_count"]
                a,b,c,v,t,value,fixed = bounds[cap]
                if r["rule"]=="mean":
                    assert fixed>=r["blocked_count"]
                assert value<=r["harm"]*d
                yield dict(method=method,rule=r["rule"],k=k,denom=d,prs=r["prs"],harm=r["harm"],
                           cap=cap,other_blocked=cap/d,blocked=r["blocked"],fixed_count=fixed,
                           threshold=fixed/d,left_other=a,left_harm=b,right_other=c,right_harm=v,
                           right_n=t.numerator,right_d=t.denominator,upper=float(value/d),
                           gap=float((r["blocked_count"]-value)/d))


def main():
    root = RESULTS / "tables"
    menus = {r["url"]:r for r in read(root/"retention_changes.csv")
             if r["frame"] in "IJKLM" and r["method"]=="ordinary"}
    grid = defaultdict(lambda: defaultdict(list))
    for r in read(root/"retention_cells.csv"):
        if r["url"] in menus:
            grid[r["url"]][r["method"]].append(r)
    assert set(grid)==set(menus) and len(grid)==39
    assert all(len(table[m])==N for table in grid.values() for m in METHODS)
    unit = max(float(t["ratio0"]).as_integer_ratio()[1]
               for table in grid.values() for t in table["ordinary"])
    sets = {k: [] for k in range(1,N+1)}
    rows, examples = [], []
    meta = masks(N)
    for url, table in grid.items():
        cells = table["ordinary"]
        assert len({t["index"] for t in cells}) == N
        numbers = [float(t["ratio0"]) for t in cells]
        scores = products(numbers, unit)
        cards, pairs, tag = decision(table,meta,numbers,unit,scores,menus[url])
        rows.extend(cards)
        examples.extend(pairs)
        for i in range(1,len(scores)):
            sets[i.bit_count()].append((scores[i], tag))
    summary = list(collect(rows))
    bound = list(oracle(sets,summary))
    assert len(rows)==39*3*3*N and len(bound)==3*3*N
    for g in read(root/"retention_gates.csv"):
        if g["rule"] not in CHECKS or g["scope"] not in ("later","public",*"IJKLM"):
            continue
        item, = [r for r in summary if r["method"]=="ordinary" and r["scope"]==g["scope"]
                 and r["rule"]==g["rule"] and r["k"]==N]
        for p,q in (("prs","prs"),("harm","harm"),("denied_other","other_blocked"),
                    ("passed_loss","missed"),("denied_loss","blocked")):
            assert int(g[p])==item[q]
    for name,records in (("cases",rows), ("summary",summary), ("pairs",examples), ("bounds",bound)):
        write_csv(root/f"width_{name}.csv", records)
        print(name,len(records))


if __name__ == "__main__":
    main()
