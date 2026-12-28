"""Pair local, one-site and full-model effects without mixing the two panels."""
from collections import Counter
from math import isfinite

from .primary import BOARD, PREVIOUS, read, write

FIRST = ("study", "pr", "model", "length", "chunk", "op", "size", "batch", "path", "tokens", "p", "pattern")
LATER = ("case", "study", "pr", "model", "index", "geometry", "dtype", "batch", "size", "timer", "scope")
STAGES = ("local", "one", "full")
SIDES = ("a100_", BOARD)
STATES = ("faster", "slower", "inside", "unresolved")


def label(stage, lo, hi):
    assert 0 < lo <= hi and isfinite(hi)
    if stage == "local":
        return "slower" if lo > 1.2 else "faster" if hi < 1 / 1.1 else "other"
    if hi < .99:
        return "faster"
    if lo > 1.01:
        return "slower"
    return "inside" if lo >= .99 and hi <= 1.01 else "unresolved"


def index(folder, later):
    data = read(folder / ("later_transfer_cases.csv" if later else "transfer_settings.csv"))
    rows = [r for r in data if not later or r["rule"] == "primary"]
    fields = LATER if later else FIRST
    grouped = {tuple(t[k] for k in fields): t for t in rows}
    assert len(grouped) == len(rows) == (314 if later else 281)
    return grouped


def paired(panel, table, folder):
    """Use the original serialized keys. A bypass or an invalid case keeps its own record."""
    later = panel == "later_models"
    fields = LATER if later else FIRST
    left, right = index(PREVIOUS, later), index(folder, later)
    capacity = {}
    if later:
        for r in read(folder / "backend_unavailable.csv"):
            k = r["model"], r["pr"], r["index"]
            spec = r["arm"], r["required"], r["limit"]
            assert int(spec[1]) > int(spec[2])
            # Each run stops at its first failed launch. The randomized
            # order can expose different arms with different requirements.
            runs = capacity.setdefault(k, {})
            assert r["run"] not in runs
            runs[r["run"]] = spec
    both = ("sites", "active", "url") if later else ("n", "active", "url", "site", "single_arm", "full_arm")
    for row in read(table):
        key = tuple(row[k] for k in fields)
        old, new = left.pop(key), right.pop(key)
        assert all(old[k] == new[k] for k in both), key
        if later:
            assert row["url"] == old["url"]
        else:
            assert row["arm"] == old["full_arm"]
        # The second design encodes a flag. The first counts active sites.
        sites = int(old["sites" if later else "n"])
        active = int(old["active"]) * (sites if later else 1)
        assert 0 <= active <= sites
        out = dict(panel=panel, fingerprint=row["fingerprint"], url=old["url"],
                   sites=sites, active=active,
                   single_arm=old.get("single_arm", ""), **{k: row[k] for k in fields})
        if new["status"] == "unavailable":
            assert later and new["study"] == "backend" and new["valid"] == "0"
            runs = capacity.pop((new["model"], new["pr"], new["index"]))
            assert set(runs) == {"0", "1", "2"}
            out["shared_limit"], = {spec[2] for spec in runs.values()}
            for run in sorted(runs):
                out["ada_arm" + run], out["shared_required" + run], _ = runs[run]
        for side, t in zip(SIDES, (old, new), strict=True):
            status = t["status"]
            assert status in ("eligible", "bypass", "unstable", "invalid", "unavailable")
            out[side + "status"] = status
            out[side + "admitted"] = t["admitted"]
            if later:
                assert status == row[side + "status"]
                full = row[side + "full"] if status == "eligible" else status
            else:
                full = row[side + "both"]
                assert full == t["full"]
            out[side + "endpoint"] = full
            for stage in STAGES:
                # The later report uses 'local' for a planned phase name on
                # excluded rows. It must never be interpreted as a judgement.
                valid = status == "eligible"
                state = t[stage] if valid else ""
                out[side + stage] = state
                for k in ("ratio", "lo", "hi"):
                    column = stage + "_" + k
                    out[side + column] = t[column] if valid else ""
                if valid:
                    ratio = float(t[stage + "_ratio"])
                    assert ratio > 0 and isfinite(ratio)
                    assert state == label(stage, float(t[stage + "_lo"]), float(t[stage + "_hi"])), (key, stage)
                    if later:
                        assert row[side + stage] == state
                        assert row[side + stage + "_ratio"] == t[stage + "_ratio"]
        out["paired_stages"] = int(all(out[s + "status"] == "eligible" for s in SIDES))
        out["paired_endpoint"] = int(all(out[s + "endpoint"] in STATES for s in SIDES))
        assert not out["paired_stages"] or out["paired_endpoint"]
        yield out
    assert not left and not right and not capacity


def summarize(rows, panel):
    assert len({r["fingerprint"] for r in rows}) == len(rows)
    for stage in ("endpoint", *STAGES):
        subset = "paired_endpoint" if stage == "endpoint" else "paired_stages"
        population = [q for q in rows if int(q[subset])]
        counts = Counter(tuple(q[side + stage] for side in SIDES) for q in population)
        assert counts
        for (a, b), n in sorted(counts.items()):
            yield dict(panel=panel, population=subset, stage=stage, a100=a, rtx6000_ada=b,
                       count=n, total=len(population), prs=len({r["url"] for r in population}))


def compare(folder, tables, out):
    effects, totals = [], []
    for panel in ("models", "later_models"):
        rows = list(paired(panel, tables / f"device_{panel}.csv", folder))
        effects.extend(rows)
        totals.extend(summarize(rows, panel))
    write(out / "model_changes.csv", effects)
    write(out / "model_transitions.csv", totals)

