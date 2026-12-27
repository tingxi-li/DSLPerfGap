"""Paired graph summaries. Requests, not repeated graph replays, are clusters."""
import argparse
from collections import Counter, defaultdict
from functools import lru_cache
from itertools import product
import math
from pathlib import Path
import statistics as st

import numpy as np

from .build import RESULTS
from .stats import data, write_csv

STUDIES = {
    "awq": ("op", "pr", "model", "size", "batch"),
    "sites": ("op", "pr", "model", "size", "batch"),
    "kv_history": ("pr", "model", "length", "chunk"),
    "attention_scope": ("pr", "model", "length", "chunk"),
    "lm_scope": ("pr", "model", "path", "batch", "tokens"),
    "air_model": ("pr", "model", "batch", "p"),
    "lookup": ("pr", "model", "length", "pattern"),
    "rank_local": ("pr", "mode", "batch", "length", "rank", "pattern"),
}
ROOT = RESULTS/"tables"
N = 6
REPLAY = ("run", "phase", "prep", "index", "layer")
COUNTS = {"kv_history": 24, "awq": 28, "sites": 19, "attention_scope": 24, "lm_scope": 150, "air_model": 24, "lookup": 12}
# Baselines and transfer iterate only the original seven studies.
GRAPH_COUNTS = {**COUNTS, "vmoba": 12, "bnb_scope": 54}


@lru_cache(maxsize=4)
def middle(n):
    """Order-rank multiplicities for the median under all n**n resamples."""
    assert 1 <= n <= 6
    a = np.array(list(product(range(n), repeat=n)), dtype=np.int32)
    a.sort(axis=1)
    indexes, weights = np.unique(a[:, [(n-1)//2, n//2]], axis=0, return_counts=True)
    assert sum(weights) == n**n
    return indexes[:, 0], indexes[:, 1], weights


def cluster(values):
    """Exact percentile interval for six equally weighted request clusters."""
    a = np.sort(np.array(values, dtype=float))
    assert np.isfinite(a).all()
    i, j, weights = middle(len(a))
    medians = (a[i]+a[j])/2
    ids = medians.argsort()
    p = weights[ids].cumsum()
    k = np.searchsorted(p, [.025*p[-1], .975*p[-1]], side="left")
    return float(np.median(a)), float(medians[ids[k[0]]]), float(medians[ids[k[1]]])


def by(rows, keys):
    grouped = defaultdict(list)
    for x in rows:
        grouped[tuple(x.get(k) for k in keys)].append(x)
    return grouped


def describe_cell(study, row):
    return {k: row.get(k) for k in STUDIES[study]}


def extract_checks(study, rec):
    """Keep pair agreement separate from deviations relative to a stock network."""
    pair = rec.get("pair", {})
    stock = rec.get("reference", rec.get("stock", {}))
    if study == "air_model":
        passed = pair["passed"] and stock["passed"] and rec["same_logits"]
    else:
        passed = rec["passed"]
    default_exact = passed if study in ("lookup", "rank_local") else None
    exact = pair.get("exact", rec.get("exact", default_exact))
    count = pair.get("predictions", 0)
    if study == "air_model":
        count = rec["batch"]
    if study == "attention_scope" and rec["phase"] == "full":
        count = 1
    pair_top = pair.get("same_top1")
    native_top = stock.get("same_top1")
    if rec.get("top1") is not None:
        native_top = int(rec["top1"])
    return dict(valid=int(passed), exact=None if exact is None else int(exact),
                pair_l2=pair.get("rel_l2"), stock_l2=stock.get("rel_l2"),
                stock_ok=rec.get("anchor_ok", stock.get("passed", stock.get("strict"))),
                strict=pair.get("strict"), stock_strict=stock.get("strict"),
                predictions=count, same_top1=pair_top, stock_top1=native_top,
                pair_support=pair.get("support_xor"), stock_support=stock.get("support_xor"),
                pair_tv=pair.get("tv_max"), stock_tv=stock.get("tv_max"),
                parent_equal=rec.get("parent_exact"), same_logits=rec.get("same_logits"))


def request_key(study, x, sensitive=True):
    return tuple(x.get(k) for k in STUDIES[study]) + (
        x["run"], x.get("phase", "rank"), x.get("layer"), x.get("index"),
        x.get("request") if sensitive else None)


def request_effect(x, arm):
    old, new = x["samples"]["old"], x["samples"][arm]
    assert len(old) == len(new) == len(x["order"])
    assert min(old+new) > 0 and math.isfinite(sum(old+new))
    ratios = [b/a for a, b in zip(old, new)]
    gaps = [b-a for a, b in zip(old, new)]
    return dict(old_us=st.median(old), new_us=st.median(new), ratio=st.median(ratios),
                delta=st.median(gaps), blocks=len(old))


def extract(study, records, reqs, scores, traces):
    checks = {}
    setup = Counter()
    if study == "rank_local" and records[1]["mode"] == "grid":
        return
    assert not any(x.get("smoke") for x in records)
    for x in records:
        if x["kind"] == "setup":
            setup[request_key(study, x, sensitive=False)] += x["capture_s"]+x["warm_s"]
        if x["kind"] == "trace":
            traces.append({"study": study, **x})
        if x["kind"] == "combined":
            assert x["passed"]
        if x["kind"] != "check":
            continue
        key = request_key(study, x)+(x["arm"],)
        assert key not in checks
        info = extract_checks(study, x)
        checks[key] = info
        scores.append(dict(study=study, **describe_cell(study, x), run=x["run"],
                           phase=x.get("phase", "rank"), index=x.get("index"), layer=x.get("layer"),
                           request=x["request"], arm=x["arm"], **info))
    for x in records:
        if x["kind"] != "time":
            continue
        key = request_key(study, x)
        setup_key = request_key(study, x, sensitive=False)
        if study in ("lookup", "rank_local"):
            setup_key = tuple(None if k == "pattern" else v
                              for v, k in zip(setup_key, (*STUDIES[study], *range(5)), strict=True))
        assert setup[setup_key] > 0, (study, setup_key)
        names = sorted(x["samples"])
        assert all(sorted(s) == names for s in x["order"])
        ref = checks.get(key+("old",))
        if ref is None:
            assert study == "sites" and x["phase"] == "module"
        for name in names:
            if name == "old":
                continue
            info = checks[key+(name,)]
            valid = bool(info["valid"] and (ref is None or ref["valid"]))
            reqs.append(dict(study=study, **describe_cell(study, x), run=x["run"], phase=x["phase"],
                        prep=x.get("prep"), index=x.get("index"), layer=x.get("layer"),
                        arm=name, request=x["request"], valid=int(valid), exact=info["exact"],
                        setup_s=setup[setup_key], wall_s=x["wall_s"], **request_effect(x, name)))


def max_of(items):
    keep = [x for x in items if x is not None]
    return max(keep, default=None)


def all_of(items):
    keep = list(items)
    return int(all(keep)) if None not in keep else None


def sum_of(items):
    keep = list(items)
    return sum(keep) if None not in keep else None


def process(reqs, study):
    keys = ("study",)+STUDIES[study]+REPLAY+("arm",)
    for vals, items in by(reqs, keys).items():
        assert sorted(x["request"] for x in items) == list(range(N)), (vals, len(items))
        ratio, lo, hi = cluster([x["ratio"] for x in items])
        delta, dl, dh = cluster([x["delta"] for x in items])
        yield dict(**dict(zip(keys, vals)), ratio=ratio, lo=lo, hi=hi, delta=delta,
                   delta_lo=dl, delta_hi=dh, old_us=st.median(x["old_us"] for x in items),
                   new_us=st.median(x["new_us"] for x in items), n=N,
                   valid=all_of(c["valid"] for c in items), exact=all_of(c["exact"] for c in items),
                   setup_s=items[0]["setup_s"], wall_s=sum(x["wall_s"] for x in items))


def checks_table(rows, study):
    keys = ("study",)+STUDIES[study]+("phase", "layer", "index", "arm")
    for vals, items in by(rows, keys).items():
        assert len(items) == N*3
        assert len({(x["run"], x["request"]) for x in items}) == len(items)
        rec = dict(zip(keys, vals))
        rec.update(n=len(items))
        for k in ("valid", "stock_ok", "strict", "stock_strict", "exact", "parent_equal", "same_logits",
                  "predictions", "same_top1", "stock_top1", "pair_support", "stock_support"):
            rec[k] = sum_of(x[k] for x in items)
        for k in ("pair_l2", "stock_l2", "pair_tv", "stock_tv"):
            rec[k] = max_of(x[k] for x in items)
        yield rec


def confirm(rows, study):
    keys = ("study",)+STUDIES[study]+REPLAY[1:]
    for vals, items in by(rows, keys).items():
        arms = {a: sorted(z, key=lambda x: x["run"]) for (a,), z in by(items, ("arm",)).items()}
        aa = arms.get("aa")
        if vals[keys.index("phase")] == "full":
            assert aa is not None
        for name, triple in arms.items():
            assert [d["run"] for d in triple] == [0, 1, 2]
            record = dict(zip(keys, vals))
            a, b, c = triple
            valid = int(b["valid"] and c["valid"])
            calibrated = int(all(d["valid"] and abs(d["ratio"]-1) < .01 for d in aa[1:])) if aa else None
            record.update(arm=name, valid=valid,
                          exact=all_of(d["exact"] for d in triple[1:]),
                          valid_screen=a["valid"], stable_aa=calibrated,
                          worst_aa=max(abs(d["ratio"]-1) for d in aa[1:]) if aa else None,
                          old_us=(b["old_us"]+c["old_us"])/2, new_us=(b["new_us"]+c["new_us"])/2,
                          delta=(b["delta"]+c["delta"])/2, ratio=(b["ratio"]+c["ratio"])/2,
                          lower=min(b["lo"], c["lo"]), upper=max(b["hi"], c["hi"]),
                          alarm=int(a["ratio"] > 1.2 and a["valid"]),
                          harm20=int(valid and min(b["lo"], c["lo"])>1.20),
                          gain10=int(valid and max(b["hi"], c["hi"])<1/1.1))
            for eps, flag in ((.005, "half"), (.01, "material"), (.02, "double")):
                record[flag] = (None if not valid or calibrated != 1 else
                                1 if record["lower"] > 1+eps else
                                -1 if record["upper"] < 1-eps else 0)
            for r, d in enumerate(triple):
                for field in ("ratio", "delta", "lo", "hi", "old_us", "new_us", "wall_s", "setup_s"):
                    record[field+str(r)] = d[field]
            yield record


def graph_study(study, folder=RESULTS, dest=ROOT):
    reqs, scores, traces = [], [], []
    inputs = sorted((folder/study).glob("*.jsonl.gz"))
    if study == "kv_history":
        inputs = [p for p in inputs if not p.name.startswith("mixed-")]
    assert inputs, study
    for f in inputs:
        extract(study, data(f), reqs, scores, traces)
    runs = list(process(reqs, study))
    agreements = list(checks_table(scores, study))
    table = list(confirm(runs, study))
    full = [x for x in table if x["phase"] == "full"]
    if study in GRAPH_COUNTS:
        names = dict(kv_history="new", awq="all", sites="all", lm_scope="all", air_model="new",
                     attention_scope="new", lookup="new", vmoba="new", bnb_scope="all")
        assert sum(x["arm"] == names[study] for x in full) == GRAPH_COUNTS[study]
    else:
        assert study=="rank_local"
        assert len([x for x in table if x["arm"] == "new"]) == 2*3*8*2*2
    out = dict(requests=reqs, runs=runs, checks=agreements, summary=table)
    if dest:
        for suffix, rows in out.items():
            write_csv(dest/f"{study}_{suffix}.csv", rows)
        if full:
            write_csv(dest/f"{study}_full.csv", full)
    print(study, len(inputs), len(reqs), "invalid requests", sum(not x["valid"] for x in reqs),
          "full rows", len(full))
    return dict(**out, traces=traces)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--study", choices=STUDIES, nargs="+", default=tuple(STUDIES))
    cli.add_argument("--root", type=Path, default=RESULTS)
    cli.add_argument("--dest", type=Path, default=ROOT)
    args = cli.parse_args()
    for name in args.study:
        graph_study(name, args.root, args.dest)
