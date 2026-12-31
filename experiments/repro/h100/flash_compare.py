"""Match LMDeploy #3465 across devices, preserving each native parent.

The two fixed warp counts are exploratory contrasts from the original blocks.
On a device where a count differs from the parent it uses the 'warp' control
on the landed program. No claim about a counterfactual parent is implied.
"""
from statistics import mean

import numpy as np

from archive import digest
from experiments.merge.design import read
from experiments.merge.stats import data, interval, write_csv


PARENT = {"a100": 4, "h100_pcie": 8}


def timings(tables, board):
    parent_warps = PARENT[board]
    inventory = tables / "inventory.csv" if board == "a100" else tables.parents[1] / "audit/inventory.csv"
    files = {t["job"]: t for t in read(inventory) if t["arm"] == "flash_tiles"}
    assert set(files) == {f"tiles-{r}" for r in range(3)}
    cases = {}
    for run in range(3):
        name = f"tiles-{run}"
        path = tables.parent / "flash_tiles" / (name + ".jsonl.gz")
        assert digest(path) == files[name]["file_sha"]
        for x in data(path):
            if x["kind"] != "time":
                continue
            assert x["run"] == run and x["inner"] == {"single": 1, "series": 8}[x["phase"]]
            k = x["index"], x["phase"], run
            assert k not in cases
            cases[k] = x
    assert len(cases) == 238 * 2 * 3
    expected = {"old": (64, parent_warps, 4), "warp": (64, 12-parent_warps, 4),
                "new": (128, 8, 3)}
    seen = set()
    for t in read(tables / "flash_tiles_checks.csv"):
        arm = t["arm"]
        if arm not in expected:
            continue
        assert int(t["valid"]) and int(t["BLOCK_M"]) == 128
        assert tuple(int(t[f]) for f in ("BLOCK_N", "num_warps", "num_stages")) == expected[arm]
        seen.add((int(t["index"]), int(t["run"]), arm))
    assert seen == {(i, r, k) for i, phase, r in cases for k in expected}
    draws = {(int(t["index"]), int(t["run"])): t for t in read(tables / "flash_tiles_draws.csv")}
    endpoint = {(int(t["index"]), t["phase"]): t for t in read(tables / "flash_tiles_summary.csv")
                if t["start"] == "old" and t["end"] == "new"}
    assert len(draws) == 714 and len(endpoint) == 476
    return cases, draws, endpoint


def contrast(trials, start):
    intervals = []
    for trial in trials:
        s = trial["samples"]
        a, b = np.asarray(s[start]), np.asarray(s["new"])
        assert a.shape == b.shape == (31,)
        assert np.all(np.isfinite(a) & np.isfinite(b) & (a > 0) & (b > 0))
        intervals.append(interval(b / a))
    first, second = intervals[1:]
    lo, hi = min(first[1], second[1]), max(first[2], second[2])
    return dict(ratio=mean([first[0], second[0]]), lower=lo, upper=hi,
                harm=int(lo > 1.20), gain=int(hi < 1/1.10))


def flash_tiles(a100, h100, temp):
    boards = {"a100": timings(a100, "a100"), "h100_pcie": timings(h100, "h100_pcie")}
    left, right = boards.values()
    assert all(x.keys() == y.keys() for x, y in zip(left, right, strict=True))
    rows = []
    for i, phase in sorted(left[2]):
        identity = ("index", "phase", "pr", "family", "stage", "q", "past", "causal", "mode", "params")
        row = {k: left[2][i, phase][k] for k in identity}
        assert all(row[k] == right[2][i, phase][k] for k in identity)
        for r in range(3):
            x, y = left[0][i, phase, r], right[0][i, phase, r]
            assert x["position"] == y["position"] and x["order"] == y["order"]
            a, h = left[1][i, r], right[1][i, r]
            assert a["params"] == h["params"] == row["params"]
            for field in ("logical", "input", "reference"):
                assert len(a[field]) == len(h[field]) == 64
                row[f"match_{field}{r}"] = int(a[field] == h[field])
        row["matched"] = int(all(row[f"match_logical{r}"] and row[f"match_input{r}"] for r in range(3)))
        for board, (cases, _, summary) in boards.items():
            t = summary[i, phase]
            assert t["valid"] == "1"
            trials = [cases[i, phase, r] for r in range(3)]
            for start in ("old", "warp"):
                width = PARENT[board] if start == "old" else 12 - PARENT[board]
                values = contrast(trials, start)
                if start == "old":
                    assert all(float(t[k]) == v for k, v in values.items())
                    row[board + "_native_warps"] = width
                for k, v in values.items():
                    row[f"{board}_w{width}_{k}"] = v
        rows.append(row)
    for phase in ("single", "series"):
        for only_common in (False, True):
            subset = [t for t in rows if t["phase"] == phase and (not only_common or t["matched"])]
            print(phase, len(subset), "matched" if only_common else "all",
                  {k: sum(t[k] for t in subset) for k in rows[0] if k.endswith(("_harm", "_gain"))})
    path = temp / "flash_tiles.csv"
    write_csv(path, rows)
    return path, path.name
