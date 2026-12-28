"""Compare the Q and T timing protocols on the same held-out K–M inputs."""
from collections import Counter, defaultdict
from math import isfinite

from .primary import BOARD, PREVIOUS, read, write
from .studies import SIDES, keyed

# Both studies re-read the original timing blocks. Use a single copy.
CHAINS = ("original", "cold1", "warm1", "cold16", "warm16")
ORDERS = ("pair", "two_old", "two_new", "after_old", "after_new", "self", "opposite", "balanced")
KEY = ("study", "pr", "index", "phase")


def decision(r, chain):
    """Keep each verification ratio. Q and T use different point summaries."""
    if r["valid"] == "0":
        assert not r["harmed"] and not r["gain"]
        return dict(label="missing")
    assert r["valid"] == "1"
    lo, hi, extra = (("lower", "upper", "delta_lower") if chain else ("lo", "hi", "delta_lo"))
    low, high, lower_us = (float(r[k]) for k in (lo, hi, extra))
    assert 0 < low <= high and isfinite(high) and isfinite(lower_us)
    assert int(r["harmed"]) == (low > 1.2) and int(r["gain"]) == (high < 1 / 1.1)
    large = int(r["harm2" if chain else "plus2"])
    assert large == (low > 1.2 and lower_us > 2)
    return dict(label="loss" if low > 1.2 else "gain" if high < 1 / 1.1 else "other",
                ratio1=r["ratio1"], ratio2=r["ratio2"], lo=r[lo], hi=r[hi], plus2=large)


def regimes(src):
    q = keyed(src, "chain_cells", KEY)
    t = keyed(src, "predecessor_pairs", KEY)
    keys = {k[:3] for k in q}
    assert len(keys) == 391
    assert q.keys() == {(*k, p) for k in keys for p in CHAINS}
    assert t.keys() == {(*k, p) for k in keys for p in ("original", *ORDERS)}
    for k in sorted(keys):
        first = q[*k, "original"]
        assert all(first[f] == t[*k, "original"][f] for f in ("op", "dev", "ip"))
        # Both readers must independently reproduce the two verification
        # rounds, the interval and the verdict of the original schedule.
        assert decision(first, True) == decision(t[*k, "original"], False), k
        for p in CHAINS + ORDERS:
            r = (q if p in CHAINS else t)[*k, p]
            assert all(r[f] == first[f] for f in ("op", "dev", "ip"))
            if first["dev"] == "0":
                yield (*k, p), dict(op=r["op"], inplace=r["ip"], **decision(r, p in CHAINS))


def totals(rows, phase, population):
    result = dict(phase=phase, population=population, inputs=len(rows), prs=len({r["url"] for r in rows}))
    for s in SIDES:
        lost = [r for r in rows if r[s+"label"] == "loss"]
        labels = Counter(r[s+"label"] for r in rows)
        assert labels.keys() <= {"gain", "loss", "other"}
        result.update({s+"loss": len(lost), s+"loss_prs": len({r["url"] for r in lost}),
                       s+"gain": labels["gain"], s+"plus2": sum(r[s+"plus2"] for r in lost),
                       s+"retained_loss": sum(r[s+"original"] == "loss" for r in lost)})
    result["both_loss"] = sum(r["a100_label"] == r[BOARD+"label"] == "loss" for r in rows)
    result["same_label"] = sum(r["a100_label"] == r[BOARD+"label"] for r in rows)
    return result


def compare(folder, dest):
    source = {s: dict(regimes(d)) for s, d in zip(SIDES, (PREVIOUS, folder))}
    held = {(q["pr"], q["index"]): q for q in read(dest / "primary_inputs.csv") if q["frame"] in "KLM"}
    assert source[SIDES[0]].keys() == source[SIDES[1]].keys()
    assert len(held) == 23 * 16 and len(source[BOARD]) == len(held) * (len(CHAINS) + len(ORDERS))
    groups = defaultdict(list)
    for key, ref in source["a100_"].items():
        study, pr, i, ph = key
        base = held[pr, i]
        assert {"aten": "K", "lanes": "L", "lm": "M"}[study] == base["frame"]
        row = dict(study=study, pr=pr, index=i, phase=ph, url=base["url"], op=ref["op"], inplace=ref["inplace"],
                   common=int(base["common"]), frozen=int(base["frozen"]))
        for s in SIDES:
            r = source[s][key]
            assert r["op"] == row["op"] and r["inplace"] == row["inplace"]
            original = base[s + "raw_label"]
            if ph == "original":
                assert r["label"] == original, key
                assert all(r.get(k, "") == base[s+k] for k in ("ratio1", "ratio2")), key
            row[s+"original"] = original
            row.update({s+k: v for k, v in r.items() if k not in ("op", "inplace")})
        groups[ph].append(row)
    write(dest / "regime_inputs.csv", (r for ph in CHAINS + ORDERS for r in groups[ph]))
    write(dest / "regime_summary.csv", (totals([r for r in groups[ph] if r[scope]], ph, scope)
                                         for scope in ("common", "frozen") for ph in CHAINS + ORDERS))

