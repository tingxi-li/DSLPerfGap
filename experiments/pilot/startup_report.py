"""First-invocation costs and amortization inferred from full model measurements."""
from collections import defaultdict
from math import ceil
from statistics import median

from .assets import REV, digest
from .report import RESULTS, ratio, read, save, stats
from .schedule import CACHES

ARMS = ("source", "target", "span", "channels", "static")
MODELS = {"source": "all", "target": "all_new", "static": "all_static", "stock": "stock"}


def cycles(seconds, microseconds_saved):
    if microseconds_saved <= 0:
        return None
    return ceil(max(0., seconds) * 1e6 / microseconds_saved)


def forward_cost(raw):
    blocks = defaultdict(list)
    for r in raw:
        if r["kind"] == "time" and r["phase"] == "full":
            blocks[r["pixels"], r["batch"]].append(r)
    assert len(blocks) == 9 and all(len(t) == 10 for t in blocks.values())
    result = defaultdict(float)
    for observed in blocks.values():
        values = stats(observed)
        for base in ("source", "target", "stock"):
            result[base] += median(values[MODELS[base]]-values["all_static"])
    return result


def inspect(raw, path, cache, run):
    header = raw[1]
    assert header["kind"] == "startup_plan" and header["external"] == REV
    assert header["sha"] == digest(path) and header["cache"] == cache and header["run"] == run
    assert header["arms"] == list(ARMS) and (header["prior_files"] == 0) == (cache == "fresh")
    assert raw[-2]["kind"] == "files" and raw[-2]["after"] > 0
    original = read(path)
    expected = [(s["pixels"], s["batch"], g["index"], g["elements"])
                for s in original if s["kind"] == "decision" for g in s["groups"]]
    groups = defaultdict(lambda: defaultdict(list))
    for item in raw:
        if "index" in item:
            key = item["pixels"], item["batch"], item["index"], item["elements"]
            groups[key][item["kind"]].append(item)
    assert list(groups) == expected and len(groups) == 108
    for (px, batch, idx, span), rows in groups.items():
        assert len(rows["time"]) == (cache == "reuse")
        checks = {r["arm"]: r for r in rows["check"]}
        assert len(rows["check"]) == len(rows["startup"]) == len(ARMS)
        assert sorted(checks) == sorted(r["arm"] for r in rows["startup"]) == sorted(ARMS)
        for order, r in enumerate(rows["startup"]):
            arm = r["arm"]
            exact = checks[arm]["exact"]
            assert len(exact) == 3 and r["wall_s"] > 0
            result = dict(run=run, cache=cache, pixels=px, batch=batch, first=idx, span=span, arm=arm,
                          order=order, first_s=r["wall_s"], kernels=r["kernels"], cubin=r["cubin"],
                          exact=all(exact), output=exact[0], mean=exact[1], rstd=exact[2])
            if rows["time"]:
                time, = rows["time"]
                assert len(time["order"]) == 21 and set(time["samples"]) == set(ARMS)
                times = time["samples"]
                rel, lo, hi = ratio(times[arm], times["target"])
                result.update(us=median(times[arm]), vs_new=rel, lo=lo, hi=hi)
            yield result


def tables(root):
    raw, costs, payoff = [], [], []
    for run in (0, 1):
        match = root / f"shapes{run}.jsonl.gz"
        savings = forward_cost(read(match))
        schedule = []
        for cache in CACHES:
            path = root / f"special_{cache}{run}.jsonl.gz"
            rows = list(inspect(read(path), match, cache, run))
            raw.extend(rows)
            schedule.append([r["arm"] for r in rows])
            elapsed = {}
            for arm in ARMS:
                group = [r for r in rows if r["arm"] == arm]
                elapsed[arm] = sum(r["first_s"] for r in group)
                binaries = [r["cubin"] for r in group if r["cubin"]]
                assert len(binaries) == group[-1]["kernels"] > 0
                costs.append(dict(run=run, cache=cache, arm=arm, first_s=elapsed[arm],
                                  calls=len(group), kernels=len(binaries), unique_cubins=len(set(binaries)),
                                  equal=sum(r["exact"] for r in group)))
            for base, saved in savings.items():
                extra = elapsed["static"] - elapsed.get(base, 0.)
                count = cycles(extra, saved)
                payoff.append(dict(run=run, cache=cache, baseline=base, saved_us_per_cycle=saved,
                                   additional_s=extra, cycles=count, forwards=count*9 if count is not None else None))
        assert schedule[0] == schedule[1]
    save(root / "first_calls.csv", raw)
    save(root / "specializations.csv", costs)
    save(root / "amortization.csv", payoff)


if __name__ == "__main__":
    import argparse
    from pathlib import Path
    cli = argparse.ArgumentParser()
    cli.add_argument("--out", type=Path, default=RESULTS)
    tables(cli.parse_args().out)
