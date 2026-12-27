"""Independent stdlib check of the A100 mapping traces, effects and primary decisions.

Run with python3 -I -S experiments/merge/check_mapping.py from any directory.
No local imports, NumPy or CUDA. All ratios use the log precision exactly.
"""
import csv
from fractions import Fraction as F
import gzip
from hashlib import sha256
import json
from math import comb
from pathlib import Path
import struct

ROOT = Path(__file__).resolve().parent
TABLES = ROOT / "results/tables"
PR = ("43354", "6835", "11053", "6998")
BOUNDS = {"ordinary": 10, "sign": 9, "joint": 2}  # offsets from an end, zero based
UP, DOWN = F(6, 5), F(10, 11)


def read(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def index(name, *columns):
    table = read(TABLES / f"mapping_{name}.csv")
    values = {tuple(t[c] for c in columns): t for t in table}
    assert len(table) == len(values)
    return values


def check_trace(t, q, cell, p, item):
    m, size = int(cell["m"]), int(cell["length"])
    a = t["arm"]
    block_count = len(t["ids"])
    if a.startswith("w"):
        assert p in PR[:2]
        w = int(a[1:])
        assert q["grid"] == [512, 1, 1] and q["block"] == [w, 256 // w, 1]
        # Each active lane visits the same residue class on every pass.
        assigned = tuple(m // (131072 // w) * len(range(lane % w, size, w))
                         for lane in range(256))
        active = 512
    else:
        assert p in PR[2:]
        splits = 2 if a == "idle" else int(a[1:])
        assert q["grid"] == [m, 32 if a == "idle" else splits, 1] and q["block"] == [256, 1, 1]
        assigned = (size // splits,) * 256
        active = m * splits
    assert len(t["pattern_id"]) == block_count == q["grid"][0] * q["grid"][1]
    useful = set()
    check = sha256()
    pats = [struct.pack("<256i", *row) for row in t["patterns"]]
    live = struct.pack("<256i", *assigned)
    for b, (smid, which) in enumerate(zip(t["ids"], t["pattern_id"], strict=True)):
        assert smid >= 0 and 0 <= which < len(pats)
        actual = pats[which]
        assert actual == (live if b < active else bytes(1024))
        check.update(struct.pack("<i", smid))
        check.update(actual)
        if b < active:
            useful.add(smid)
    assert check.hexdigest() == t["trace_sha"]
    assert t["useful_sms"] == len(useful) == int(item["useful_sms"]) <= 108
    assert active == t["useful_blocks"] == int(item["useful_blocks"])
    assert active * sum(v > 0 for v in assigned) == t["participants"] == int(item["threads"])
    assert t["participants"] / (256 * block_count) == float(item["fraction"])
    assert max(assigned) == int(item["per_thread"])
    assert active * sum(assigned) == int(item["elements"]) == t["elements"]
    assert t["elements"] == int(cell["work"]) // (4 if p == "11053" else 1)
    return len(useful)


def load_run(p, r, grid, exe, times, measured, sm):
    arms = ("old", "aa", "new") + (("w1", "w4", "w32") if p in PR[:2] else ("y2", "y8", "y32", "idle"))
    phases = () if r == "3" else ("evict", "repeat")
    sub = "attempts/mapping_preflight" if r == "3" else "results/mapping"
    with gzip.open(ROOT / sub / f"{p}-{r}.jsonl.gz", "rt") as f:
        data = [json.loads(t, parse_float=F) for t in f]
    assert data[0]["gpu"] == "NVIDIA A100-SXM4-40GB" and data[1]["sm_count"] == 108
    assert data[-1]["kind"] == "done" and data[-2]["count"] == len(grid)
    assert all(v.get("valid", True) for v in data)
    checks, seen, traces, init, log_order = set(), set(), set(), {}, set()
    for v in data:
        if "hw" in v:
            hw = v["hw"]
            assert hw["sm"] == hw["mem"] == 1215 and not hw["other"]
        kind = v["kind"]
        if kind == "setup":
            c = v["case"]
            i = str(c["index"])
            assert grid[i] == {k: str(x) for k, x in c.items()}
            assert i not in init and set(v["nodes"]) == set(arms)
            init[i] = v
            assert v["nodes"]["old"] == v["nodes"]["aa"]
            assert v["probes"] == (dict.fromkeys(arms, 3) if p == "6835" and r == "3" else {})
            assert len({v["output"][a] for a in arms[3:]}) == 1
            kernels = set()
            for a in arms:
                row = exe[p, r, i, a]
                assert row["result"] == v["reference"]
                nodes = v["nodes"][a]
                assert len(nodes) == int(row["nodes"])
                q, = [n for n in nodes if n.get("kernel") == row["kernel"]]
                assert q["shared"] == int(row["shared"])
                for key in ("grid", "block"):
                    assert q[key] == [int(row[key + "_" + axis]) for axis in ("x", "y")] + [1]
                if a in arms[3:]:
                    kernels.add((q["kernel"], q["shared"]))
            assert len(kernels) == 1
        elif kind == "trace":
            i, a = str(v["index"]), v["arm"]
            row = exe[p, r, i, a]
            q, = [n for n in init[i]["nodes"][a] if n.get("kernel") == row["kernel"]]
            sm[p, r, i, a] = check_trace(v, q, grid[i], p, row)
            assert (i, a) not in traces
            traces.add((i, a))
        elif kind == "time":
            phase = v["phase"]
            assert phase not in seen and phase in phases
            seen.add(phase)
            expected = {i + ":" + a for i in grid for a in arms}
            assert len(v["order"]) == 31 and set(v["samples"]) == expected
            for seq in v["order"]:
                assert set(seq) == expected and len(seq) == len(expected)
                assert tuple(seq) not in log_order
                log_order.add(tuple(seq))
            for i in grid:
                row = times.pop((p, r, i, phase))
                col = {}
                for a in arms:
                    values = v["samples"][i + ":" + a]
                    assert len(values) == 31 and all(x > 0 and 1_000_000 % x.denominator == 0 for x in values)
                    assert sorted(values)[15] == F(row[a])
                    col[a] = values
                drift = sorted(x / y for x, y in zip(col["aa"], col["old"]))[15]
                drift_us = sorted(x - y for x, y in zip(col["aa"], col["old"]))[15]
                reliable = F(20, 21) <= drift <= F(21, 20) or abs(drift_us) < 2
                assert int(row["stable"]) == reliable
                measured[p, phase, r, i] = col, reliable
        elif kind == "check":
            assert v["count"] == len(arms)
            checks.add((str(v["index"]), v["phase"]))
    assert set(grid) == set(init) and set(phases) == seen
    assert traces == {(i, a) for i in grid for a in arms[3:]}
    assert checks == {(i, tag) for i in grid for tag in (*phases, "trace")}
    return len(grid) * len(arms)


def refs(p):
    row = dict(duplicate="aa/old", historical="new/old new/aa")
    if p in PR[:2]:
        row.update(wide="w32/w1", narrow="w4/w32", intermediate="w4/w1",
                   one_vs_new="w1/new", wide_vs_new="w32/new")
    else:
        row.update(split="y32/y2", middle="y8/y2", sham="idle/y2", extra="y32/idle",
                   two_vs_parent="y2/old y2/aa", full_vs_parent="y32/old y32/aa",
                   full_vs_new="y32/new")
    return row


def verify_sample(cols, template, method, row, stable):
    start = BOUNDS[method]
    raw = []
    for run in cols:
        tests = []
        for expr in template.split():
            top, bottom = expr.split("/")
            r, d = [], []
            for j in range(31):
                first, *rest = [(val[top][j] / val[bottom][j], val[top][j] - val[bottom][j]) for val in run]
                r.append(rest[0][0] / first[0] if rest else first[0])
                d.append(rest[0][1] - first[1] if rest else first[1])
            tests.append([sorted(r), sorted(d)])
        raw.append(tests)
    answer = []
    for k, (name, tag) in enumerate((("ratio", ""), ("delta", "d"))):
        vals = [[ref[k] for ref in run] for run in raw]
        mids = [sum(v[15] for v in tests) / len(tests) for tests in vals]
        for j, val in enumerate(mids):
            assert float(val) == float(row[name + str(j)])
        lo = min(dist[start] for tests in vals[1:] for dist in tests)
        hi = max(dist[30 - start] for tests in vals[1:] for dist in tests)
        point = (mids[1] + mids[2]) / 2
        assert [float(row[x]) for x in (name, tag + "lo", tag + "hi")] == list(map(float, (point, lo, hi)))
        answer.append((lo, hi, point))
    (low, high, _), (dl, dh, _) = answer
    assert int(row["stable"]) == stable
    assert int(row["minus2"]) == (stable and dh < -2)
    assert int(row["plus2"]) == (stable and dl > 2)
    label, sign = "unstable", "unstable"
    if stable:
        label = ("gain" if high < DOWN else "loss" if low > UP else
                 "inside" if DOWN < low and high < F(11, 10) else "open")
        sign = "lower" if high < 1 else "higher" if low > 1 else "open"
    assert row["label"] == label and row["sign"] == sign
    return answer, stable, label, sign


def adjudicate(row, store, sm):
    p, phase, key = (row[k] for k in ("pr", "scope", "method"))
    a, b, j = (row[k] for k in ("a", "b", "pair"))
    def rec(what, where):
        return store[p, phase, key, "pair" if where == "P" else "cell", j if where == "P" else where, what]
    def compare(tag, var, at, limit=DOWN, higher=False):
        ((lo, hi, center), _), good, _, sign = rec(var, at)
        assert [float(row[tag + s]) for s in ("", "_lo", "_hi")] == list(map(float, (center, lo, hi)))
        if tag != "native_I":
            assert sign == row[tag + "_sign"]
        val = ("unstable" if not good else "support" if (lo > limit if higher else hi < limit)
               else "refute" if (hi <= limit if higher else lo >= limit) else "open")
        assert row[tag + "_pred"] == val
        return val
    prediction = p in ("43354", "11053")
    compare("native_I", "historical", "P", UP if prediction else 1 / UP, prediction)
    left, right = rec("historical", a)[2], rec("historical", b)[2]
    assert (row["native_a"], row["native_b"]) == (left, right)
    assert int(row["reversal"]) == ({left, right} == {"loss", "gain"})
    target = ("gain", "loss") if prediction else ("loss", "gain")
    assert row["direction_pred"] == ("not_predicted" if p == "6998" else
                                     "observed" if (left, right) == target else "not_confirmed")
    if p in PR[:2]:
        ok = True  # exact thread patterns at both endpoints, checked at source
        control = "narrow"
        tests = [compare("wide_B", "wide", b, UP, True), compare("narrow_B", "narrow", b),
                 compare("I", "wide", "P", UP, True), compare("Q", "narrow", "P")]
        start, end = "wide", "intermediate"
    else:
        ok = all(sm[p, r, b, "y32"] >= 2 * sm[p, r, b, "y2"] and
                 min(sm[p, r, a, "y32"], sm[p, r, a, "y2"]) >= 98 for r in ("1", "2"))
        control = "split"
        tests = [compare("split_B", "split", b), compare("extra_B", "extra", b),
                 compare("Q", "split", "P")]
        start, end = "two_vs_parent", "full_vs_parent"
        assert row["idle_alone"] == rec("sham", b)[2]
    assert row["target"] == ("verified" if ok else "no_movement")
    result = ("unresolved" if not ok or "unstable" in tests else
              "refute" if "refute" in tests else "unresolved" if "open" in tests else "support")
    assert row["result"] == result
    for point, tag in ((a, "a"), (b, "b")):
        ((lo, hi, mid), (dl, dh, dm)), good, _, _ = rec(control, point)
        for name, value in zip(("lo", "hi", "ratio", "dlo", "dhi", "delta"), (lo, hi, mid, dl, dh, dm)):
            assert float(row[f"{tag}_{name}"]) == float(value)
        if point == a:
            assert int(row["costs_a"]) == (good and dl > 0)
        else:
            assert int(row["saves_b"]) == (good and dh < 0)
    before, after = rec(start, "P")[0][0][-1], rec(end, "P")[0][0][-1]
    assert int(row["toward_one"]) == (max(before, 1 / before) > max(after, 1 / after))


def main():
    if not __debug__:
        raise RuntimeError("assertions required")
    exe = index("execution", "pr", "run", "index", "arm")
    times = index("times", "pr", "run", "index", "scope")
    results = index("effects", "pr", "scope", "method", "kind", "index", "pair", "test")
    pred = index("predictions", "pr", "scope", "method", "pair")
    raw, sm, verified = {}, {}, {}
    count, checks, tails = 0, 0, 0
    for p in PR:
        grid = {v["index"]: v for v in read(ROOT / "mapping_grid.csv") if v["pr"] == p}
        pairs = {v["pair"]: v for v in read(ROOT / "mapping_pairs.csv") if v["pr"] == p}
        prime, = [v for v in pairs.values() if v["role"] == "primary"]
        assert tuple(int(prime[k]) for k in ("a_m", "a_l", "b_m", "b_l")) == (
            (131072, 32, 131072, 1) if p in PR[:2] else (256, 32, 4, 2048))
        for r in ("3", "0", "1", "2"):
            count += load_run(p, r, grid, exe, times, raw, sm)
        for phase in ("evict", "repeat"):
            for kind, table in (("cell", grid), ("pair", pairs)):
                for ident, spec in table.items():
                    ids = [ident] if kind == "cell" else [spec["a"], spec["b"]]
                    cols = [[raw[p, phase, r, i][0] for i in ids] for r in ("0", "1", "2")]
                    stable = all(raw[p, phase, r, i][1] for i in ids for r in ("1", "2"))
                    for tag, template in refs(p).items():
                        tails += 8 * len(template.split())
                        for method in BOUNDS:
                            row = results.pop((p, phase, method, kind, spec.get("index", ""),
                                               spec.get("pair", ""), tag))
                            verified[p, phase, method, kind, ident, tag] = verify_sample(
                                cols, template, method, row, stable)
            for v in pairs.values():
                for method in BOUNDS:
                    row = pred.pop((p, phase, method, v["pair"]))
                    assert all(v[k] == row[k] for k in v)
                    if v["role"] != "scale":
                        adjudicate(row, verified, sm)
                        checks += 1
    assert count == len(exe) and not (results or times or pred)
    assert 0 < tails <= 200000
    assert 200000 * sum(comb(31, k) for k in range(3)) / 2**31 < .05
    master = [t for t in read(TABLES / "mapping_predictions.csv") if t["role"] == "primary"]
    assert all(all(r.get(k, "") == v for k, v in t.items())
               for r, t in zip(master, read(TABLES / "mapping_primary.csv"), strict=True))
    assert len(master) == 24 and checks == 48
    print(f"Verified {count} graph configurations, {len(sm)} probes, {len(verified)} effects,"
          f" {tails} tails and {checks} prediction rows from 16 logs.")


if __name__ == "__main__":
    main()
