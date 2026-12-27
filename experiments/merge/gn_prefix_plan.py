"""Fixed source pairs, rollout prefixes and input partitions for Liger #1112."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from functools import lru_cache
from hashlib import sha256
from math import ceil
from random import Random

from .build import HERE
from .design import read
from .partitions import hashed, vision
from .rollout_design import MODELS, sites
from .site_assets import image_indices
from .stats import write_csv

FILE = HERE/"gn_prefix_inputs.csv"
N = 11
FIELDS = ("model", "size", "batch")
ORIGINS = ("git", "release")
SIMPLE = ("old", "aa", "first", "rest", "all")
SPECIAL = ("divisor", "constants", "every")
BLOCKS = {"graph": 15, "eager": 11}
VERSIONS = ("5057ca8799f2ad2d7e36a1c1440a68f4f037f27b", "dea3a772e18bb2610341f7bd9e7ecb1284bec023")


def seed(model, r):
    return 8481456+1000*MODELS.index(model)+100000*r


def fold(r, smoke=False):
    assert 0 <= r < 3 and (not smoke or r == 0)
    return 14 if smoke else 11+r


def labels(key, r, smoke=False):
    m, _, b = key
    f, n = fold(r, smoke), 1 if smoke else N
    if m == "unet":
        return [[302141+f*1000+b*10+j] for j in range(n)]
    return image_indices(f, n, b)


def caption(k, n):
    assert 1 <= k <= n and n >= 8
    return {1:"first", ceil(n/4):"quarter", ceil(n/2):"half", n:"all"}.get(k, f"p{k:02d}")


def deployments(names, mode):
    """Fully assign each site to a historical side, even for all-old."""
    assert mode in BLOCKS and len(set(names)) == len(names)
    out = dict(stock="stock")
    n = len(names)
    for src in ORIGINS:
        def add(label, which, alternative=None):
            arm = src+"_"+label
            assert arm not in out
            out[arm] = {s: (alternative or src+"_new") if i in which else src+"_old"
                        for i, s in enumerate(names)}
        for label, idx in zip(SIMPLE, [[], [], [0], range(1, n), range(n)], strict=True):
            add(label, idx)
        if mode == "graph":
            counts = range(2, n) if src == "git" else (ceil(n/4), ceil(n/2))
            for k in counts:
                add(caption(k, n), range(k))
            if src == "git":
                add("divisor", [0], "divisor")
                add("constants", [0], "constants")
                add("every", range(n), "constants")
    return out


def generated():
    table = vision()
    @lru_cache(None)
    def sha(i):
        return sha256(table[i].as_py()["bytes"]).hexdigest()
    # K4b has transformation hashes in its ledger. Check original encodings here too.
    prev = {sha(int(i)) for x in read(HERE/"guard_requests.csv") if x["model"] != "unet"
            for i in x["source"].split()}
    for key in sites():
        m, size, b = key
        for trial in range(4):
            smoke, r = trial == 3, trial % 3
            for j, ids in enumerate(labels(key, r, smoke)):
                if m == "unet":
                    values = [hashed([ids[0], b, size])]
                else:
                    values = [sha(i) for i in ids]
                    assert prev.isdisjoint(values)
                yield dict(model=m, size=size, batch=b, run=r, smoke=int(smoke),
                           fold=fold(r, smoke), request=j, sources=" ".join(map(str, ids)),
                           rows=" ".join(values), content=hashed(values))


def validate(items):
    """Offline checks also enforce no repeated identities across processes *within* a setting."""
    known, imgs, seeds = set(), set(), set()
    for name, field in (("partitions", "sources"), ("rollout_batches", "labels")):
        for row in read(HERE/f"{name}.csv"):
            if row["origin"] in ("imagenette", "rng"):
                known.update(row["rows"].split())
                (imgs if row["origin"]=="imagenette" else seeds).update(map(int, row[field].split()))
    for row in read(HERE/"guard_requests.csv"):
        (seeds if row["model"]=="unet" else imgs).update(map(int, row["source"].split()))
    frame = list(range(3925))
    Random(41129).shuffle(frame)
    imgs.update(frame[:1152]+frame[1728:2920])
    out = defaultdict(list)
    seen = defaultdict(set)
    identities = {}
    for t in items:
        k = (t["model"], int(t["size"]), int(t["batch"]))
        assert k in sites()
        r, smoke, j = int(t["run"]), int(t["smoke"]), int(t["request"])
        assert smoke in (0, 1) and int(t["fold"]) == fold(r, smoke)
        ids = list(map(int, t["sources"].split()))
        assert ids == labels(k, r, smoke)[j]
        values = t["rows"].split()
        assert len(values) == len(set(values)) == len(ids) == len(set(ids))
        assert hashed(values) == t["content"] and all(len(bytes.fromhex(v))==32 for v in values)
        if k[0] == "unet":
            assert seeds.isdisjoint(ids) and values == [hashed([ids[0], k[2], k[1]])]
        else:
            assert imgs.isdisjoint(ids)
        assert known.isdisjoint(values) and seen[k].isdisjoint(values)
        seen[k].update(values)
        for idx, val in zip(ids, values, strict=True):
            assert identities.setdefault(idx, val) == val
        assert j == len(out[k, r, bool(smoke)])
        out[k, r, bool(smoke)].append(t)
    assert len(out)==len(sites())*4 and len(sites())==8
    assert Counter(map(len,out.values())) == {1:8, N:24}
    return dict(out)


@lru_cache(None)
def requests():
    return validate(read(FILE))


if __name__ == "__main__":
    cli = ArgumentParser()
    cli.add_argument("--record", action="store_true")
    cli.add_argument("--source", action="store_true")
    args = cli.parse_args()
    if args.record or args.source:
        rows = [{k:str(v) for k,v in x.items()} for x in generated()]
        validate(rows)
        if args.record:
            assert not FILE.exists()
            write_csv(FILE, rows)
        assert read(FILE) == rows
    table = requests()
    print("settings", len(sites()), "requests", sum(len(q) for (k,r,s),q in table.items() if not s),
          "distinct images", len({t for (k,r,s),q in table.items() if k[0]!="unet" and not s
                                  for a in q for t in a["sources"].split()}))
