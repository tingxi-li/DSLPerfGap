"""Verify the SM-count-dependent top-k dispatch in #28713 from captured CUDA graph nodes."""
from argparse import ArgumentParser
from collections import Counter
import gzip
import json
from pathlib import Path
import re

from .primary import BASE, HERE, PREVIOUS, ROUNDS, contents, judge, read, trial, write
from .studies import SIDES, keyed, paired

PR = "28713"


def route(arm, width, rows, sms):
    if arm in ("old", "aa"):
        return "bitonic" if width <= 1024 else "cub"
    if width <= 512 or (1 < rows <= sms and width <= 1024):
        return "bitonic"
    return "radix" if rows > 1 or width > 4096 else "cub"


def identify(kernels):
    primary = kernels[0]
    if "k_argsort_f32_i32" in primary:
        return "bitonic"
    if "top_k_radix_init" in primary:
        return "radix"
    if "init_indices" in primary:
        assert any("cub" in k.lower() for k in kernels)
        return "cub"
    raise ValueError(primary)


def menu_records(raw, pr, r, sms):
    with gzip.open(raw / f"suite/{pr}-{r}.jsonl.gz", "rt") as f:
        env, plan, *body, end, done = map(json.loads, f)
    assert env["seed"] == 961340 + 7 * int(pr) + r and not plan["smoke"]
    assert (plan["pr"], plan["run"]) == (int(pr), r)
    assert done["kind"] == "done" and end["kind"] == "summary"
    records = {}
    for t in body:
        kind = t["kind"]
        i = str(t["index"])
        if kind == "case":
            assert i not in records and t["position"] == len(records)
            records[i] = dict(params=t["params"], orders={}, paths={})
        record = records[i]
        if kind == "input":
            record.update(draw=t["draw"], digest=t["digest"])
        if kind == "setup":
            q = record["params"]
            assert set(t["nodes"]) == {"old", "aa", "new"}
            for arm, nodes in t["nodes"].items():
                kernels = [v["kernel"] for v in nodes if v["kind"] == 0]
                if pr == PR:
                    actual = identify(kernels)
                    assert actual == route(arm, q["width"], q["rows"], sms)
                    assert q["stratum"] == route("new", q["width"], q["rows"], 108)
                else:
                    symbol, = kernels
                    match = re.search(r"__nv_bfloat16Li(\d+)ELi(\d+)ELb(\d)E", symbol)
                    assert match
                    actual = "vector" if match.group(3) == "1" else "scalar"
                record["paths"][arm] = actual
            assert record["paths"]["aa"] == record["paths"]["old"]
        if kind == "time":
            assert len(t["order"]) == 31 and t["phase"] not in record["orders"]
            record["orders"][t["phase"]] = t["order"]
        if kind == "finish":
            record["valid"] = t["valid"]
            if t["valid"]:
                assert record["paths"]
                assert record["orders"].keys() == {"direct", "graph"}
    assert len(records) == end["total"] == (711 if pr == PR else 84)
    assert set(end["wrong"]) == {int(i) for i, row in records.items() if not row["valid"]}
    return records


def suite(root, dest):
    """Keep the 108-SM strata for the test order. Report observed graph routes separately."""
    grid = read(BASE.parent / "suite_grid.csv")
    assert len(grid) == 795
    reports = []
    for folder in (PREVIOUS, root / "reports"):
        cells = keyed(folder, "suite_cells", ("pr", "index", "phase"))
        dispatch = keyed(folder, "suite_dispatch", ("pr", "index", "run"))
        assert len(cells) == 2 * len(grid) and len(dispatch) <= 3 * len(grid)
        reports.append((cells, dispatch))
    rows = []
    for pr in (PR, "33137"):
        trials = [[menu_records(source, pr, r, sms) for source, sms in ((BASE, 108), (root / "merge", 142))]
                  for r in ROUNDS]
        for left, right in trials:
            assert list(left) == list(right)
        for q in (x for x in grid if x["pr"] == pr):
            i = q["index"]
            row = {k: q[k] for k in ("pr", "index", "width", "rows", "k", "ties", "inf",
                                      "ci", "perf", "held", "public", "prior", "stratum")}
            paths = [set(), set()]
            exact = aligned = 0
            for pair in trials:
                a, b = (t[i] for t in pair)
                assert a["params"] == b["params"] and {k: str(v) for k, v in a["params"].items()} == q
                assert a["draw"] == b["draw"]
                exact += a["digest"] == b["digest"]
                if a["valid"] and b["valid"]:
                    aligned += list(a["orders"].items()) == list(b["orders"].items())
                for j, t in enumerate((a, b)):
                    if t["paths"]:
                        paths[j].add((t["paths"]["old"], t["paths"]["new"]))
            for board, seen, (cells, dispatch) in zip(("a100", "ada"), paths, reports, strict=True):
                assert len(seen) <= 1
                row[board + "_old"], row[board + "_new"] = next(iter(seen), ("", ""))
                for run, trial_pair in zip(ROUNDS, trials, strict=True):
                    kernels = trial_pair[int(board == "ada")][i]["paths"]
                    observed = dispatch.get((pr, i, str(run)))
                    assert bool(observed) == bool(kernels)
                    if observed:
                        assert observed["proxy"] == q["stratum"]
                        assert all(kernels[k] == observed[k] for k in ("old", "new"))
                for phase in ("direct", "graph"):
                    cell = cells[pr, i, phase]
                    assert all(cell[k] == q[k] for k in ("width", "rows", "k", "stratum"))
                    for field in ("valid", "stable", "ratio", "harmed", "gain"):
                        row[f"{board}_{phase}_{field}"] = cell[field]
            row.update(input_hash_matches=exact, paired_orders=aligned,
                       observed_change=int(paths[0] != paths[1]) if all(paths) else "")
            rows.append(row)
    assert len(rows) == len(grid)
    write(dest / "suite_routes.csv", rows)


def measure(raw, sms, row):
    i = row["index"]
    n, m = int(row["n"]), int(row["rows"])
    observed = {a: route(a, n, m, sms) for a in ("old", "aa", "new")}
    times = []
    capture = n <= 1024 or m == 1
    for run in ROUNDS:
        _, items = contents(raw / f"ggml/{PR}-{run}.jsonl.gz")
        events = [t for t in items[PR, i] if t["kind"] not in ("complete", "done")]
        status, stats = trial("I", i, events, run, "direct")
        if status != "ok":
            return dict(valid=0, reason=status, observed=0)
        times.append(stats)
        setup, = (v for v in events if v["kind"] == "setup")
        nodes = setup["nodes"]
        assert bool(nodes) == capture
        if capture:
            assert nodes.keys() == observed.keys()
            for arm, seq in nodes.items():
                kernels = [v["kernel"] for v in seq if v["kind"] == 0]
                assert identify(kernels) == observed[arm], (sms, i, arm, kernels)
    return dict(valid=1, observed=int(capture), old=observed["old"], new=observed["new"],
                ratio1=times[1]["ratio"], ratio2=times[2]["ratio"], label=judge("I", *times[1:])["raw_label"])


def compare(raw, dest):
    plan = [r for r in read(BASE.parent / "ggml_inputs.csv") if r["pr"] == PR]
    assert len(plan) == 204 and sum(r["core"] == "1" for r in plan) == 17
    rows = []
    for q in plan:
        prev, ada = measure(BASE, 108, q), measure(raw, 142, q)
        item = {k: q[k] for k in ("pr", "index", "n", "rows", "k", "core", "dev", "stratum")}
        for name, result in (("a100", prev), ("ada", ada)):
            item.update({f"{name}_{field}": v for field, v in result.items()})
        if prev["valid"] and ada["valid"]:
            assert prev["new"] == q["stratum"]
            assert prev["old"] == ada["old"]
            item["observed_change"] = int(prev["new"] != ada["new"]) if (prev["observed"] and ada["observed"]) else ""
        rows.append(item)
    write(dest / "topk_routes.csv", rows)
    print("Top-k graph paths, different / same / no common capture", Counter(t.get("observed_change", "") for t in rows))


def submissions(folder, dest):
    """Check the historical trigger separately from the instrumented replay windows."""
    from experiments.merge.submit_design import CASES, HITS

    def coords(t):
        return tuple(int(t[k]) for k in ("n", "m", "k"))

    identity = "run j chosen n m k side cap seed order within fingerprint".split()
    before, after = (keyed(f, "submit_calls", identity) for f in (PREVIOUS, folder))
    assert before.keys() == after.keys() and len(before) == 8 * 2 * 2 * 3
    stock = {}
    for trial in paired(folder, "topk_native", "n m k mode", "valid ratio0 ratio1 ratio2 harmed", 126):
        if trial["mode"] == "stock":
            trial["targeted"] = int(coords(trial) in CASES)
            for s in SIDES:
                assert trial[s + "valid"] == "1"
                trial[s + "hit"] = int(float(trial[s + "ratio0"]) > 1.20)
            stock[coords(trial)] = trial
    assert len(stock) == 42 and {k for k, t in stock.items() if t["a100_hit"]} == set(HITS)
    write(dest / "stock_topk.csv", stock.values())
    rows = []
    for t in paired(folder, "submit_cases", "j cap chosen n m k",
                    "valid ratio steady old_replay_share new_replay_share ratio_harm steady_harm", 16):
        x = coords(t)
        assert x == CASES[int(t["j"])] and int(t["chosen"]) == stock[x]["a100_hit"]
        for s in SIDES:
            t[s + "stock0"] = stock[x][s + "ratio0"]
            if t[s + "valid"] != "1":
                for metric in ("ratio", "steady", "ratio_harm", "steady_harm"):
                    t[s + metric] = ""
        rows.append(t)
    write(dest / "submit_topk.csv", rows)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=HERE / "results/merge")
    parser.add_argument("--out", type=Path, default=HERE / "results/tables")
    args = parser.parse_args()
    if not __debug__ or args.out.resolve().is_relative_to(BASE.resolve()):
        parser.error("Enable assertions and use a separate Ada destination")
    compare(args.raw, args.out)
