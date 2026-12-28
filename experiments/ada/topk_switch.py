"""Check the Paddle #45312 launch policy and align the original 18-event blocks with Ada."""
import gzip
from itertools import product
import json
from math import isfinite
from random import Random

from .primary import BASE, read, write

WIDTHS = (8192, 32768, 131072, 262144)
KS = (*range(1, 10), 25, 32, 64)
CASES = tuple(product(WIDTHS, KS))
PREP = dict(cold="evict", repeat="repeat")
EXTRA = {"b128c1", "b128c5"}


def threads(n, sms):
    """Paddle GetGpuLaunchConfig1D, one value per thread, 512-thread upper limit."""
    for waves in (2, 4):
        size = n // (waves * sms)
        if size < 512:
            return max(64, 1 << (size - 1).bit_length())
    return 512


def chosen(n, k, sms):
    return f"b{threads(n, sms)}c{min(5, max(1, k // 5))}"


def node(name):
    b, s = map(int, name[1:].split("c"))
    symbol = f"_ZN6paddle9operators12KeMatrixTopKIfLi{s}ELi{b}EEEvPT_iPlPKS2_iiiiib"
    return [dict(kind=0, kernel=symbol, status=0, grid=[1, 1, 1], block=[b, 1, 1], shared=0)]


def projected(block):
    """Recover the historical random order, retaining every shared name."""
    return [name for name in block if name.split("_", 1)[1] not in EXTRA]


def blocks(folder, r, sms):
    with gzip.open(folder / f"45312-{r}.jsonl.gz", "rt") as stream:
        env, panel, donors, *body, end, done = map(json.loads, stream)
    seed = 9234621 + 3790011 * r
    assert env["seed"] == seed and panel["pr"] == 45312 and panel["run"] == r and panel["smoke"] == (r == 3)
    assert donors["unique"] and end["kind"] == "complete" and end["count"] == 48 and not end["failures"]
    assert done["kind"] == "done"
    widths = {64: 8192, 256: 32768, 512: 131072}
    if sms == 142:
        widths.update({128: 32768, 256: 65536})
        assert donors["sms"] == env["board"]["sms"] == sms
        assert donors["replicas"] == {chosen(n, k, sms): [n, k] for n, k in product(widths.values(), (4, 64))}
    bank = {chosen(n, k, sms) for n, k in product(widths.values(), (4, 64))}
    assert len(bank) == len(widths) * 2 and donors["nodes"] == {name: node(name) for name in bank}
    names = bank | {"new", "old", "aa"}
    events = {f"{order}_{a}" for order, a in product(("rise", "fall"), names)}
    queue = list(range(48))
    Random(seed + 9837).shuffle(queue)
    items = iter(body)
    result = {}
    for pos, i in enumerate(queue):
        def take(kind):
            row = next(items)
            assert (row["kind"], row["pos"], row["index"], row["run"], row["pr"]) == (kind, pos, i, r, 45312)
            return row

        case, setup = take("case"), take("setup")
        n, k = CASES[i]
        assert (case["params"]["n"], case["params"]["k"]) == (n, k)
        assert setup["matched"] and setup["identical_arguments"]
        assert setup["nodes"] == dict(donors["nodes"], old=node("b256c5"), aa=node("b256c5"), new=node(chosen(n, k, sms)))

        def check(stage):
            record = take("check")
            assert record["stage"] == stage and record["valid"] and record["safe"]
            assert record["versions"].keys() == {"rise", "fall"}
            for q in record["versions"].values():
                assert q.keys() == names and all(t["intact"] and t["matches"] == dict(y=True, a=True) for t in q.values())

        check("direct")
        check("captured")
        phases = {}
        if r != 3:
            for _ in PREP:
                t = take("time")
                mode = t["phase"]
                assert mode not in phases and t["prep"] == PREP[mode] and t["inner"] == 1
                assert len(t["order"]) == 31 and t["samples"].keys() == events
                for order in t["order"]:
                    assert set(order) == events and len(order) == len(events)
                for samples in t["samples"].values():
                    assert len(samples) == 31 and all(isfinite(v) and v > 0 for v in samples)
                phases[mode] = [projected(seq) for seq in t["order"]]
                check(mode)
        assert take("finish")["valid"]
        result[i] = case["params"], case["hashes"], list(phases.items())
    assert not list(items)
    return result


def columns(reports, sms):
    paths = read(reports / "topk_switch_paths.csv")
    versions = read(reports / "topk_switch_versions.csv")
    scores = {(int(q["index"]), q["phase"], q["arm"], q["order"]): q for q in versions}
    assert len(scores) == len(versions) == 96 * 2 * (9 if sms == 142 else 7)
    out = {}
    for row in paths:
        i, phase = int(row["index"]), row["phase"]
        n, k = CASES[i]
        assert row["valid"] == "1" and (int(row["n"]), int(row["k"])) == (n, k)
        assert row["chosen"] == chosen(n, k, sms)
        result = {s: row[s] for s in ("chosen", "stable", "aa", "matched")}
        for label, arm in (("native", "new"), ("fixed", chosen(n, k, 108))):
            # Fixed compares the same compiled specialization on both machines.
            for order in ("rise", "fall"):
                score = scores[i, phase, arm, order]
                assert score["stable"] == row["stable"]
                for key in ("ratio", "label", "strict"):
                    result[f"{label}_{order}_{key}"] = score[key]
                    if arm == "new":
                        assert row[f"native_{order}_{key}"] == score[key]
            for key, tag in (("label", "flip"), ("strict", "strict_flip")):
                pair = {result[f"{label}_{o}_{key}"] for o in ("rise", "fall")}
                result[f"{label}_{tag}"] = int(pair == {"loss", "gain"})
        for name, prefix in product(("native", "block", "capacity", "both"), ("", "strict_")):
            field = f"{name}_{prefix}flip"
            assert field not in result or str(result[field]) == row[field]
            result[field] = int(row[field])
        out[i, phase] = result
    assert len(paths) == len(out) == 96
    return out


def compare(root, out):
    smoke = blocks(root / "diagnostics/topk_switch", 3, 142)
    for r in range(3):
        before = blocks(BASE / "topk_switch", r, 108)
        after = blocks(root / "merge/topk_switch", r, 142)
        assert before == after, [i for i in before if before[i] != after[i]]
        for i in before:
            assert smoke[i][0] == before[i][0] and smoke[i][1]["x"] != before[i][1]["x"]
    rows = []
    results = dict(a100=columns(BASE / "tables", 108), ada=columns(root / "reports", 142))
    for i, (n, k) in enumerate(CASES):
        for phase in PREP:
            row = dict(pr=45312, index=i, n=n, k=k, known=smoke[i][0]["known"], phase=phase,
                       paired_orders=3 * 31, shared_events=18, ada_events=22,
                       block_changed=int(threads(n, 108) != threads(n, 142)))
            for board, values in results.items():
                row.update({f"{board}_{name}": v for name, v in values[i, phase].items()})
            rows.append(row)
    write(out / "paddle_topk.csv", rows)

