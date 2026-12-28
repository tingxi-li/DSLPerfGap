"""Published inputs and their one-coordinate edits, indexed separately by edge and destination."""
from collections import Counter

from .primary import BASE, BOARD, PREVIOUS, read, write
from .studies import SIDES, keyed


def compare(folder, tables, out):
    grid = keyed(BASE.parent, "neighbors_grid", ("pr", "index"))
    accepted = [r for r in read(tables / "device_neighbors.csv") if r["primary"] == "1"]
    inputs = {(q["pr"], q["index"]): q for q in accepted}
    assert len(accepted) == len(inputs) == len(grid) == 2455 and grid.keys() == inputs.keys()
    for k, r in inputs.items():
        assert r["kind"] == grid[k]["overlap"]
    raw = [keyed(d, "neighbors_links", ("pr", "origin", "target"), primary=True) for d in (PREVIOUS, folder)]
    assert raw[0].keys() == raw[1].keys() and len(raw[0]) == 2422
    shared = "pr frame phase origin source target overlap kind axis before after actions unit half small boundary published"
    seen = set()
    edits = []
    for key, first in raw[0].items():
        pr, origin, end = key
        src, dst = inputs[pr, origin], inputs[pr, end]
        assert src["kind"] == "public" and dst["kind"] != "public"
        assert src["phase"] == dst["phase"] == first["phase"]
        assert first["unit"] == str(int(abs(int(first["before"]) - int(first["after"])) == 1))
        result = {k: first[k] for k in shared.split()}
        result.update(public_parameters=grid[pr, origin]["params"], edited_parameters=grid[pr, end]["params"])
        for side, dataset in zip(SIDES, raw, strict=True):
            row = dataset[key]
            assert all(row[k] == first[k] for k in shared.split())
            assert src[side + "label"] == row["base_status"] and dst[side + "label"] == row["edit_status"]
            assert int(row["reversal"]) == (row["eligible"] == "1" and row["edit_status"] == "loss")
            assert src[side + "replay"] == dst[side + "replay"]
            result[side + "replay"] = src[side + "replay"]
            for k in ("eligible", "reversal", "joint_reversal", "base_status", "base_ratio",
                      "base_lo", "base_hi", "edit_status", "edit_ratio", "edit_lo", "edit_hi"):
                result[side + k] = row[k]
        seen.add((pr, end))
        edits.append(result)
    assert len(seen) == 2284 and seen == {k for k, v in inputs.items() if v["kind"] != "public"}
    write(out / "neighbor_edits.csv", edits)

    summary = []
    for scope, passed in (("fixed", None), ("replayed", "1"), ("not_replayed", "0")):
        rows = [r for r in accepted if r["kind"] != "public" and (passed is None or r[BOARD + "replay"] == passed)]
        selected = {r["pr"] for r in rows}
        edges = [e for e in edits if e["pr"] in selected]
        for which, group in (("edits", rows), ("unit_edits", None)):
            if which == "unit_edits":
                links = [e for e in edges if e["unit"] == "1"]
                group = [inputs[k] for k in sorted({(e["pr"], e["target"]) for e in links})]
            else:
                links = edges
            if not group:
                continue
            count = Counter(tuple(r[side + "label"] for side in SIDES) for r in group)
            for (a, b), n in sorted(count.items()):
                summary.append(dict(scope=scope, sample=which, unit="destination", a100=a,
                                    rtx6000_ada=b, n=n, total=len(group)))
            # One edited setting can be reached from multiple public inputs.
            for side in SIDES:
                for field in ("reversal", "joint_reversal"):
                    observed = {(r["pr"], r["target"]) for r in links if r[side + field] == "1"}
                    for name, subset in (("destination", observed), ("pr", {k[0] for k in observed})):
                        summary.append(dict(scope=scope, sample=which, unit=name, metric=field,
                                            board=side.rstrip("_"), n=len(subset),
                                            total=len(group) if name == "destination" else len({r["pr"] for r in group})))
    write(out / "neighbor_summary.csv", summary)

