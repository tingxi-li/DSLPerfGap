"""Read the three NMS controls directly from the A100 process logs, standard library only."""
import csv
import gzip
import json
import struct
from collections import Counter, defaultdict
from fractions import Fraction
from math import comb, isclose, isfinite
from pathlib import Path
from statistics import mean, median


ROOT = Path(__file__).resolve().parent / "results"
MODELS = ("retina", "fcos", "faster", "mask", "mobile", "ssd", "lite")
CENTERS = dict(early=16320, middle=16384, late=16448)


def table(name):
    with (ROOT / "tables" / (name + ".csv")).open(encoding="utf8") as f:
        yield from csv.DictReader(f)


def check(row, **values):
    for key, value in values.items():
        if isinstance(value, (int, float)):
            assert isclose(float(row[key]), value, rel_tol=1e-12, abs_tol=1e-10), (key, row[key], value)
        else:
            assert row[key] == value, (key, row[key], value)


def read(folder, name):
    with gzip.open(ROOT / ("nms_" + folder) / (name + ".jsonl.gz")) as f:
        env, lib, *events, done = map(json.loads, f)
    assert [x["kind"] for x in (env, lib, done)] == ["env", "libs", "done"]
    assert not lib["smoke"]
    inputs, pending = [], None
    for e in events:
        if e["kind"] == "input":
            assert pending is None
            pending = [e]
        elif e["kind"] == "end_input":
            assert pending
            inputs.append(pending)
            pending = None
        else:
            assert pending
            pending.append(e)
    assert pending is None
    return lib, inputs


def times(block, phase, count):
    raw = [t for t in block if t.get("phase") == phase]
    samples, = [t["samples"] for t in raw if t["kind"] == "time"]
    checks = {t["moment"]: t["checks"] for t in raw if t["kind"] == "check"}
    assert set(checks) == {"before", "after"}
    assert all(len(v) == count and all(isfinite(x) and x > 0 for x in v) for v in samples.values())
    return samples, list(checks.values())


def bound(xs, tails):
    a = sorted(xs)
    # Discrete binomial quantiles. At either end the probability excluded
    # by the order statistic is at most 1 / (20 * tails).
    k = 0
    for j in range(len(a)):
        k += comb(len(a), j)
        if 20 * tails * k > 2 ** len(a):
            assert j > 0
            return a[j - 1], a[-j]
    raise AssertionError("unresolved interval")


def ratios(x, y):
    return [a / b for a, b in zip(x, y, strict=True)]


def differences(x, y):
    return [a - b for a, b in zip(x, y, strict=True)]


def heap():
    """Reconstruct all 108 estimates conditioning on the recorded correctness checks."""
    cells = defaultdict(dict)
    mask = lambda n: n * ((n + 63) // 64) * 8
    for mode in ("native", *CENTERS):
        condition = {}
        if mode != "native":
            k = CENTERS[mode]
            condition = dict(MALLOC_MMAP_THRESHOLD_=str((mask(k - 1) + mask(k)) // 2),
                             MALLOC_TRIM_THRESHOLD_=str(128 * 1024 ** 2))
        for run in range(3):
            lib, batches = read("heap", f"{mode}-{run}")
            assert len(batches) == 9 and lib["tunables"] == condition and lib["page"] == 4096
            for h, *body in batches:
                n, geom = h["n"], h["geometry"]
                assert h["reference"]["exact"] and h["info"]["kept"] == (n if geom == "disjoint" else 1)
                for phase, pr, a, b in (("op", 8766, "host", "device"), ("op", 1704, "divide", "skip_mul"),
                                         ("copy", 0, "fresh", "reuse")):
                    s, checks = times(body, phase, 23)
                    d = a + "_aa"
                    for c in checks:
                        for key in (a, d, b):
                            assert c[key]["exact"]
                            if not pr:
                                assert c[key]["bytes"] == mask(n) and not c[key]["pinned"]
                            else:
                                assert h["paths"][key.removesuffix("_aa")]["exact"]
                    target = cells[mode, geom, n, pr]
                    assert run not in target
                    target[run] = (s[a], s[d], s[b], [c[a]["faults"] for c in checks], [c[b]["faults"] for c in checks])
    assert len(cells) == 108
    by_key = {}
    for row in table("nms_heap_effects"):
        mode, geom, n, pr = row["mode"], row["geometry"], int(row["n"]), int(row["pr"])
        data = cells.pop((mode, geom, n, pr))
        assert sorted(data) == [0, 1, 2]
        confirm = [data[1], data[2]]
        for old, dup, _, _, _ in confirm:
            assert (1/1.05 <= median(ratios(dup, old)) <= 1.05 or abs(median(differences(dup, old))) < 2)
        est = dict(screen=median(ratios(data[0][2], data[0][0])), valid=1, stable=1, bytes=mask(n))
        for j, key in enumerate(("old", "new")):
            est[key + "_us"] = mean(median(d[2*j]) for d in confirm)
            est[key + "_faults"] = median(v for d in confirm for v in d[3+j])
        est["delta"] = mean(median(differences(d[2], d[0])) for d in confirm)
        for den, key in enumerate(("ratio", "ratio_dup")):
            est[key] = mean(median(ratios(d[2], d[den])) for d in confirm)
        for count, prefix, field in ((2, "", "decision"), (864, "joint_", "strict")):
            bounds = [bound(ratios(d[2], d[j]), count) for j in (0, 1) for d in confirm]
            lo, hi = min(x[0] for x in bounds), max(x[1] for x in bounds)
            est[prefix + "lo"], est[prefix + "hi"] = lo, hi
            est[field] = "loss" if lo > 1.2 else "gain" if hi < 1/1.1 else "open"
        check(row, **est)
        if geom == "disjoint":
            by_key[mode, n, pr] = est
    assert not cells
    for mode, k in (("native", 16384), *CENTERS.items()):
        left, right = [by_key[mode, j, 8766] for j in (k - 1, k)]
        assert left["strict"] == "loss" and right["strict"] == "gain"
        print(f"#8766 {mode:6} {k-1} -> {k}   new/old {left['ratio']:.4f} -> {right['ratio']:.4f}")
    for n in (16383, 16384):
        row = by_key["middle", n, 0]
        print(f" copy {n}   fresh {row['old_us']/1000:.2f} ms, reused {row['new_us']/1000:.2f} ms,"
              f" fresh minor faults {row['old_faults']:.0f}")


def fp(number):
    return struct.unpack("<f", struct.pack("<f", number))[0]


def overlap(boxes, rounded):
    """Either exact on represented coordinates or rounded after each scalar operation."""
    cast = fp if rounded else Fraction
    def size(box):
        w = max(0, cast(box[2] - box[0]))
        h = max(0, cast(box[3] - box[1]))
        return cast(w*h)
    a, b = [[cast(s) for s in box] for box in boxes]
    inter = size([max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])])
    return cast(inter / cast(cast(size(a) + size(b)) - inter))


def witness(t):
    p = t["pair"]
    assert p["found"] and p["prior_score"] > p["score"] and p["old"] != p["new"]
    assert p["before"] == ([0, 1] if p["old"] else [0])
    assert p["after"] == ([0, 1] if p["new"] else [0])
    off = fp(fp(t["maximum"] + 1) * p["label"])
    assert off == p["offset"]
    boxes = [p["original"], p["translated"]]
    assert all(fp(x) == x for pair in boxes for xy in pair for x in xy)
    assert [[fp(x + off) for x in box] for box in boxes[0]] == boxes[1]
    threshold = fp(t["info"]["threshold"])
    rounded = [overlap(x, True) for x in boxes]
    exact = [overlap(x, False) for x in boxes]
    # The actual CUDA output was logged. Agreement with this arithmetic
    # model need not imply a particular device instruction sequence.
    assert [v <= threshold for v in rounded] == [p["old"], p["new"]]
    if (exact[0] > threshold) != (exact[1] > threshold):
        assert [v <= threshold for v in exact] == [p["old"], p["new"]]
        return None
    return p["prior"], p["first"], exact[1], rounded[1], threshold

def nms_change(data):
    """Obtain every segment and the large endpoints of the #1704 figure."""
    requests = {(t["model"], t["config"], int(t["run"]), int(t["image_id"]), t["phase"]): t
                for t in table("nms_model_requests") if t["pr"] == "1704" and t["model"] in MODELS[:2]
                and t["config"] in ("low", "limit") and t["scope"] in ("site", "all")}
    estimates = {(t["model"], t["config"], t["phase"]): t for t in table("nms_model_effects")
                 if t["pr"] == "1704" and t["model"] in MODELS[:2] and t["config"] in ("low", "limit")}
    assert len(requests) == len(data) == 288 and len(estimates) == 8
    for k, point in data.items():
        check(requests.pop(k), valid=1, active=1, **point)
    assert not requests
    for m in MODELS[:2]:
        for phase, measure in (("head", "ratio"), ("head", "delta"), ("full", "ratio")):
            images, values = defaultdict(list), []
            for cfg in ("low", "limit"):
                means = []
                for run in (1, 2):
                    block = {image: t for (model, c, r, image, p), t in data.items()
                             if (model, c, r, p) == (m, cfg, run, phase)}
                    assert len(block) == 12
                    aa = median(t["aa"] for t in block.values())
                    if phase == "head":
                        assert 1/1.05 <= aa <= 1.05 or abs(median(t["aa_us"] for t in block.values())) < 2
                    else:
                        assert .99 < aa < 1.01
                    means.append(median(t[measure] for t in block.values()))
                    for img, t in block.items():
                        images[img].append(t[measure])
                check(estimates[m, cfg, phase], valid=36, **{measure: mean(means)})
                values.append(100*(1 - mean(means)) if measure == "ratio" else -mean(means)/1000)
            assert len(images) == 24
            count = sum((x < y if (phase, measure) == ("head", "ratio") else x > y)
                        for x, y in images.values())
            assert count == (22 if (m, phase, measure) == ("retina", "head", "ratio") else 24)
            unit = "%" if measure == "ratio" else "ms"
            print(f"#1704 {m:6} {phase:4} saving in {unit:2} {values[0]:6.3f} -> {values[1]:6.3f}  "
                  f"{count}/24 {'smaller' if values[0]>values[1] else 'larger'}")


def head(k, block, run, out):
    name, cfg, image = k
    h, *body = block
    assert h["params"] == dict(threshold=.001, cap=1000 if cfg == "low" else 4000)
    site, = [q for q in body if q["kind"] == "site"]
    assert site["info"]["n"] > 0 and site["phase"] == "head"
    for label, native in (("legacy0", "divide"), ("legacy1", "skip_mul")):
        assert site["paths"][label]["exact"] and site["paths"][label]["native"] == native
    for phase, n in (("head", 17), ("full", 11)):
        samples, checks = times(body, phase, n)
        for c in checks:
            for arm in ("legacy0", "legacy0_aa", "legacy1", "stock"):
                assert c[arm]["exact"]
                if phase == "full":
                    assert all(c[arm]["fields"].values()) and all(x["exact"] and x["inputs"] for x in c[arm]["sites"])
        a, d, b = (samples[j] for j in ("legacy0", "legacy0_aa", "legacy1"))
        out[name, cfg, run, image, phase] = dict(aa=median(ratios(d, a)), aa_us=median(differences(d, a)),
                                                ratio=median(ratios(b, a)), delta=median(differences(b, a)))


def detector():
    by_id, draw = {}, {}
    for label in (*MODELS, "cap"):
        model = "faster" if label == "cap" else label
        for run in range(3):
            lib, batches = read("cap" if label == "cap" else "models", f"{model}-{run}")
            assert lib["model"] == model and lib["run"] == run
            assert len(batches) == (24 if label == "cap" else 36)
            for block in batches:
                h = block[0]
                image, cfg = int(h["image"]["image_id"]), h.get("config", h.get("cap"))
                k = label, cfg, image
                if label in MODELS[:2] and cfg in ("low", "limit"):
                    head(k, block, run, draw)
                original = [t["checks"]["gpu5"] for t in block if t.get("phase") == "full" and t["kind"] == "check"]
                assert len(original) == 2
                last = all(x["final"] for x in original)
                assert last == all(all(x["fields"].values()) for x in original)
                for q in block:
                    if q["kind"] == "site" and 5000 < q["info"]["n"] <= 25000:
                        key = k + (q["phase"],)
                        assert key not in by_id and q["paths"]["gpu5"]["path"] == "loop"
                        assert q["paths"]["gpu25"]["path"] == "offset"
                        by_id[key] = (h, q, last)
    nms_change(draw)
    return by_id

def replay(by_id):
    counts = defaultdict(Counter)
    exceptions = []
    for label in (*MODELS, "cap"):
        lib, batches = read("offset", label)
        assert label == lib["study"]
        for h, *body in batches:
            image = int(h["image"]["image_id"])
            for t in body:
                site = t["phase"]
                assert t["kind"] == "probe"
                first, q, last = by_id.pop((label, h["config"], image, site))
                assert first["tensor"] == h["tensor"] and first["image"] == h["image"] and q["info"] == t["info"]
                for old, new in (("gpu5", "old"), ("gpu25", "new")):
                    assert q["paths"][old]["indices"] == t[new]["indices"]
                assert t["new"] == t["direct"]
                assert t["stock"]["ordered"] and t["moved"]["same_set"]
                source = "synthetic" if site.startswith("rpn-") else "fresh" if label == "cap" else "original"
                z = counts[source]
                z["calls"] += 1
                assert bool(t["delta"]) == ("pair" in t) == (not t["old"]["same_set"])
                if not t["delta"]:
                    continue
                assert t["moved"]["indices"] == t["new"]["indices"] and t["moved"]["ordered"]
                z["changed"] += 1
                if source != "synthetic":
                    z["final_changed"] += int(not last)
                    z["admitted_changed"] += int(not t["old"]["prefix"])
                exception = witness(t)
                if exception:
                    exceptions.append((source, image, exception))
                else:
                    z["crossed"] += 1
    assert not by_id and len(exceptions) == 2 and exceptions[0] == exceptions[1]
    assert exceptions[0][:2] == ("synthetic", 236426)
    prior, later, exact, rounded, cut = exceptions[0][-1]
    assert exact > cut == rounded
    for row in table("nms_offset_counts"):
        if row["model"] != "all":
            continue
        z = counts.pop(row["origin"])
        check(row, **z, recovered=z["calls"], moved_sets=z["changed"], matched=z["changed"], tie=0)
        print(f"#8925 {row['origin']:9} {z['changed']:2}/{z['calls']:3} changed sets, {z['crossed']:2} exact crossings, "
              f"{row['final_changed'] or 'n/a'} different final outputs")
    assert not counts
    print(f"  synthetic 236426 ({prior}, {later}), two score assignments: translated IoU {float(exact):.12f},"
          f" step-rounded {rounded:.12f} == cutoff")


def main():
    if not __debug__:
        raise RuntimeError("Run without -O to enable the integrity checks")
    heap()
    replay(detector())


if __name__ == "__main__":
    main()
