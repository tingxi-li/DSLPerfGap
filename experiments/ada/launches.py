"""Compare LMDeploy RMSNorm launch grids recorded on both architectures.

This includes diagnostic rows, distinguished by their original core flag.
No launch descriptor is used to change the primary classification.
"""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path

from .primary import BASE, HERE, ROUNDS, contents, write

DEVICES = {"a100": (108, 64, 32), "ada": (142, 48, 24)}


def expected(q, side, gpu):
    """Recompute the source's grid limits without a CUDA context."""
    n = q["n"] * q["h"]
    if q["pr"] == 3814 and side == "old":
        return n, 4, 2
    latest = q["pr"] == 4153 and side == "new"
    sm, warp_limit, block_limit = DEVICES[gpu]
    span = 2048 if latest else 128
    rounded = 1 << (q["d"] - 1).bit_length()
    warps = min(4, (rounded + span - 1) // span)
    limit = sm * min(block_limit, warp_limit // warps)
    stages = 1 if latest else min(5, (n + limit - 1) // limit)
    return min(n, limit), warps, stages


def load(root, gpu, pr):
    seen = {}
    for run in ROUNDS:
        _, data = contents(root / f"lm/{pr}-{run}.jsonl.gz")
        assert len(data) == 148
        for (key, i), events in data.items():
            setup = [r for r in events if r["kind"] == "setup"]
            case, = (e for e in events if e["kind"] == "case")
            q = case["params"]
            assert q["op"] == "rms" and pr == int(key) == q["pr"] and int(i) == q["index"]
            if not setup:
                gap, = (e for e in events if e["kind"] == "unavailable")
                assert not any(e["kind"] == "time" for e in events)
                assert gap["arms"] and all(x["required"] > x["limit"] == 101376 for x in gap["arms"].values())
            for side in ("old", "new"):
                result = dict(available=int(bool(setup)))
                if setup:
                    node, = (t for t in setup[0]["nodes"][side] if "rms_norm_kernel" in t.get("kernel", ""))
                    blocks, warps, stages = expected(q, side, gpu)
                    assert len(setup) == 1 and node["status"] == 0
                    assert node["grid"] == [blocks, 1, 1] and node["block"] == [warps * 32, 1, 1]
                    result.update(grid=blocks, threads=warps * 32, shared=node["shared"],
                                  planned_stages=stages, kernel=node["kernel"])
                item = q, result
                assert seen.setdefault((int(i), side), item) == item
    return seen


def compare(raw, dest):
    rows = []
    for pr in (3814, 4153):
        before = load(BASE, "a100", pr)
        after = load(raw, "ada", pr)
        assert before.keys() == after.keys()
        for key in sorted(before):
            q, a = before[key]
            recipe, b = after[key]
            assert q == recipe
            row = {k: q[k] for k in ("pr", "index", "core", "dev", "n", "h", "d", "dtype", "layout")}
            row["side"] = key[1]
            for label, v in (("a100", a), ("ada", b)):
                row.update({label + "_" + k: val for k, val in v.items()})
            if a["available"] and b["available"]:
                assert a["threads"] == b["threads"]
                row.update(grid_changed=int(a["grid"] != b["grid"]),
                           shared_changed=int(a["shared"] != b["shared"]),
                           stages_changed=int(a["planned_stages"] != b["planned_stages"]))
            rows.append(row)
    write(dest / "rms_launches.csv", rows)
    print("RMSNorm launch grids", Counter(r.get("grid_changed", "unavailable") for r in rows))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=HERE / "results/merge")
    parser.add_argument("--out", type=Path, default=HERE / "results/tables")
    args = parser.parse_args()
    if not __debug__ or args.out.resolve().is_relative_to(BASE.resolve()):
        parser.error("Enable assertions and leave the A100 archive untouched")
    compare(args.raw, args.out)

