"""A standalone, standard-library recheck of the primary A100 timing result.

The two index files supply identities, exclusions and input assignments.
Read matched times from the compressed source logs. No estimated speed,
effect label or interval enters a decision. Use the exact finite bootstrap
distribution of the median instead of a random generator. The full verifier
also checks the sampling plans, correctness gates, sources and environment.
"""
import csv
import gzip
import json
from collections import Counter, defaultdict
from functools import lru_cache
from math import comb, isclose, isfinite, prod
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parent / "results"


def load(name):
    with (ROOT/"tables"/(name+"_index.csv")).open(encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def exact_rank(n):
    # P(bootstrap median <= x[k]) with 1-based ranks is the probability
    # of drawing a strict majority of observations from the first k.
    assert n > 0 and n % 2 == 1
    for k in range(1,n+1):
        numerator = sum(comb(n,j)*k**j*(n-k)**(n-j) for j in range(n//2+1,n+1))
        if 40*numerator >= n**n:
            return k
    raise ValueError(n)


def joint_rank(n, family):
    # Largest k such that P(Binomial(n, .5) < k) <= .05 / family.
    return max(k for k in range(n+1)
               if 20*family*sum(comb(n,j) for j in range(k)) <= 2**n)


@lru_cache(maxsize=9)
def log(name):
    path = (ROOT/name).resolve()
    assert path.is_relative_to(ROOT.resolve()) and name.endswith(".jsonl.gz")
    records = {}
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            if row["kind"] != "time":
                continue
            key = str(row.get("pr",row.get("id"))), str(row["index"]), row["phase"]
            assert key not in records
            records[key] = row
    assert row["kind"] == "done"
    return records


def observations(q, run, rank, strict):
    tag = str(run)
    row, = (t for (i,k,p),t in log(q["log"+tag]).items()
            if i == q["identifier"] and k == q["index"] and q["phase"] in ("original",p))
    assert int(row["run"]) == run
    arms = row["samples"]
    x,y = arms["old"],arms["new"]
    assert len(x)==len(y)==len(row["order"])==31
    assert all(isfinite(v) and v>0 for v in x+y)
    assert all(sorted(block)==sorted(arms) for block in row["order"])
    ratios = sorted(b/a for a,b in zip(x,y,strict=True))
    deltas = sorted(b-a for a,b in zip(x,y,strict=True))
    numbers = dict(old_us=median(x),new_us=median(y),ratio=median(ratios),
                   lo=ratios[rank-1],hi=ratios[-rank],delta=median(deltas),delta_lo=deltas[rank-1])
    for field,z in numbers.items():
        assert float(q[field+tag])==z, (row["phase"],q["url"],q["index"],run,field)
    return numbers["ratio"],numbers["lo"],numbers["delta_lo"],ratios[strict-1],deltas[strict-1]


def development(ratios):
    # E has a panel and an explicit worst-row guard. With one input the
    # guard is implied by the gain requirement.
    assert ratios and all(isfinite(q) and q>0 for q in ratios)
    speed = prod(1/q for q in ratios)**(1/len(ratios))
    return speed, speed>=1.10 and max(ratios)<=1.20


def audit():
    if not __debug__:
        raise RuntimeError("Run without -O to enable checks")
    records = load("change")
    raw = load("workload")
    assert len(records)==len({p["url"] for p in records})
    rank = exact_rank(31)
    strict = joint_rank(31,4*sum(v["dev"]=="0" for v in raw))
    assert strict>0
    grouped = defaultdict(list)
    for q in raw:
        if q["selected"]=="1":
            grouped[q["url"]].append(q)
    assert set(grouped)=={p["url"] for p in records}
    flags = Counter()
    cells = Counter()
    valid = processed = 0
    harmed = []
    for card in records:
        group = grouped[card["url"]]
        assert all(all(t[k]==card[k] for k in ("eligible","identifier","frame","pr")) for t in group)
        if card["eligible"]!="1":
            continue
        valid += 1
        dev, held = [], []
        for q in group:
            series = [observations(q,i,rank,strict) for i in range(3)]
            processed += len(series)
            if q["dev"]=="1":
                dev.append([x[0] for x in series])
            else:
                held.append((q,series))
        assert dev and held and (card["frame"]=="E" or len(dev)==1)
        decisions = [development(t) for t in zip(*dev,strict=True)]
        (speed,allow),_,_ = decisions
        assert isclose(float(card["speed0"]),speed,rel_tol=1e-12)
        assert all(v for _,v in decisions)==(card["repeated"]=="1")
        assert allow==(card["admitted"]=="1")
        assert all(allow==(q["in_denominator"]=="1") for q,t in held)
        if not allow:
            continue
        count = Counter()
        for q, (screen,a,b) in held:
            loss = min(a[1],b[1])>1.20
            joint = min(a[3],b[3])>1.20
            outcome = dict(confirmed=loss,plus2=loss and min(a[2],b[2])>2,
                           joint=joint,joint2=joint and min(a[4],b[4])>2)
            assert all(int(q[k])==v for k,v in outcome.items())
            assert (screen[0]>1.2)==bool(int(q["alarm"]))
            count.update(outcome)
        assert all(bool(count[k])==bool(int(card[k])) for k in outcome)
        cells.update(count)
        cells["all"] += len(held)
        flags.update({k:int(v>0) for k,v in count.items()})
        flags["all"] += 1
        if count["confirmed"]:
            harmed.append((card["url"],count["confirmed"],len(held)))
    return len(records),valid,processed,rank,strict,flags,cells,harmed


if __name__ == "__main__":
    n,eligible,groups,k,h,flags,cells,harmed = audit()
    print(f"{n} PRs, {eligible} eligible. Recomputed {groups} groups × 31 pairs.")
    print(f"Lower ranks at n=31, bootstrap {k}, simultaneous {h}.")
    print("criterion        PRs         held inputs")
    for key in ("confirmed","plus2","joint","joint2"):
        print(f"{key:15}  {flags[key]:2}/{flags['all']:<8} {cells[key]:2}/{cells['all']}")
    for url,count,size in harmed:
        print(f"{count:2}/{size:<2} {url}")
