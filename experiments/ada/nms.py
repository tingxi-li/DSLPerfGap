"""Trace the offset probes and compare detector outcomes on the original image slots."""
from collections import Counter, defaultdict
import gzip
import json
from math import isclose
from pathlib import Path
from statistics import median

from .primary import BASE, PREVIOUS, read, write
from .studies import SIDES, keyed, paired

LABELS = ("faster", "mobile", "mask", "retina", "fcos", "ssd", "lite", "cap")


def sources(study):
    if study not in LABELS:
        raise ValueError(study)
    prefix = "nms_cap/faster" if study == "cap" else f"nms_models/{study}"
    return [Path(f"{prefix}-{run}.jsonl.gz") for run in range(3)]


def observations(events, *, offset):
    """Select requests with at least one switch from a loop to a single offset call."""
    current = None
    for q in events:
        if q["kind"] == "input":
            assert current is None
            current = (q["image"], q.get("config", q.get("cap")), q["tensor"])
            phases = []
        elif q["kind"] in ("probe", "site"):
            assert current is not None and offset == (q["kind"] == "probe")
            if offset or 5000 < q["info"]["n"] <= 25000:
                phases.append(q["phase"])
        elif q["kind"] == "end_input":
            assert current is not None and len(phases) == len(set(phases))
            if phases:
                yield (*current, sorted(phases))
            else:
                assert not offset
            current = None
    assert current is None


def validate_study(raw, label, records, traces):
    child = Path(f"nms_offset/{label}.jsonl.gz")
    trace = traces[records[str(child)]["monitor"]]
    model = "faster" if label == "cap" else label
    expected, rows = [], []
    for run, path in enumerate(sources(label)):
        origin = records[str(path)]
        phase = traces[origin["monitor"]]
        assert int(phase["end_ns"]) < int(trace["start_ns"]), (path, child)
        with gzip.open(raw / path, "rt") as f:
            env, config, *events = map(json.loads, f)
        assert config["model"] == model and config["run"] == run and not config["smoke"]
        assert env["board"]["monitor"] == origin["monitor"] and events[-1]["kind"] == "done"
        selected = list(observations(events, offset=False))
        expected.extend(selected)
        rows.append(dict(study=label, run=run, source=str(path), source_sha256=origin["sha256"],
                         source_gpu=phase["gpu"], source_end_ns=phase["end_ns"], output=str(child),
                         offset_gpu=trace["gpu"], offset_start_ns=trace["start_ns"], requests=len(selected),
                         calls=sum(len(v[-1]) for v in selected)))
    with gzip.open(raw / child, "rt") as f:
        env, config, *events = map(json.loads, f)
    assert env["board"]["monitor"] == trace["monitor"] and events[-1]["kind"] == "done"
    assert config["study"] == label and config["model"] == model and not config["smoke"]
    assert config["requests"] == len(expected) and list(observations(events, offset=True)) == expected, label
    return rows


def verify(root, out):
    logs = {r["path"].removeprefix("merge/"): r for r in read(out / "records.csv") if r["path"].startswith("merge/")}
    traces = {r["monitor"]: r for r in read(out / "traces.csv")}
    rows = [r for k in LABELS for r in validate_study(root / "merge", k, logs, traces)]
    write(out / "nms_inputs.csv", rows)


def image_replays(raw):
    """Image bytes, cap, threshold and per-run order are fixed. Outputs may change."""
    def inputs(path):
        with gzip.open(path, "rt") as stream:
            for item in map(json.loads, stream):
                if item["kind"] == "input":
                    yield item
    for study in LABELS:
        for run, path in enumerate(sources(study)):
            old = list(inputs(BASE / path))
            assert len(old) == (24 if study == "cap" else 36)
            for position, (x, y) in enumerate(zip(old, inputs(raw / path), strict=True)):
                keys = set(x) - {"hw", "s", "output"}
                assert x.keys() == y.keys() and all(x[k] == y[k] for k in keys), (path, position)
                assert x["run"] == run and not x["smoke"]
                yield dict(study=study, run=run, position=position, path=str(path), slot=x["slot"],
                           image_id=x["image"]["image_id"], config=x.get("config", x.get("cap")),
                           tensor=x["tensor"], same_output_shape=int(x["output"] == y["output"]))


def model_check(rows, result):
    """Reconstruct the full forward classification from 12+12 confirmation images."""
    assert len(rows) == len({t["slot"] for t in rows}) == 36
    groups = [[t for t in rows if int(t["run"]) == r] for r in (0, 1, 2)]
    assert all(len(g) == 12 for g in groups)
    assert int(result["valid"]) == sum(int(t["valid"]) for t in rows)
    assert int(result["active"]) == sum(int(t["active"]) for g in groups[1:] for t in g)
    parents = [sorted(float(t[k]) for t in g) for k in ("ratio", "ratio_dup") for g in groups[1:]]
    lo, hi = min(g[2] for g in parents), max(g[-3] for g in parents)
    point = (median(parents[0]) + median(parents[1])) / 2
    for key, num in (("lo", lo), ("ratio", point), ("hi", hi)):
        assert isclose(float(result[key]), num, rel_tol=1e-12) and 0 < lo <= point <= hi
    stable = all(.99 < median(float(t["aa"]) for t in g) < 1.01 for g in groups[1:])
    for field, margin in (("decision", .01), ("decision2", .02)):
        if result["valid"] != "36":
            label = "invalid"
        elif not stable:
            label = "unstable"
        elif result["active"] == "0":
            label = "inactive"
        elif lo > 1 + margin:
            label = "loss"
        elif hi < 1 - margin:
            label = "gain"
        elif lo >= 1 - margin and hi <= 1 + margin:
            label = "bounded"
        else:
            label = "open"
        assert result[field] == label, (result, field, label)


def offset_calls(folder):
    """Join by actual branch activations, including any one-sided switches."""
    keys = ("origin", "model", "slot", "image_id", "config", "phase")
    tables = [keyed(p, "nms_offset_replays", keys) for p in (PREVIOUS, folder)]
    for key in sorted(tables[0].keys() | tables[1].keys()):
        row = dict(zip(keys, key, strict=True))
        for side, table in zip(SIDES, tables, strict=True):
            row[side + "switch"] = int(key in table)
            if key not in table:
                continue
            t = table[key]
            assert int(t["eligible"]) == int(t["same_inputs"] == t["reproduced"] == "1")
            assert (int(t["delta"]) != 0) == (t["same_set"] == "0")
            for field in ("n", "eligible", "delta", "moved_set", "cross", "consistent", "prefix", "final_old"):
                row[side + field] = t[field]
        yield row


def compare(raw, folder, out):
    atlas = list(image_replays(raw))
    assert len(atlas) == 828
    write(out / "nms_images.csv", atlas)
    identity = ("model", "config", "pr", "name", "phase", "scope")
    def load(name, keys):
        a, b = [keyed(p, name, keys) for p in (PREVIOUS, folder)]
        assert a.keys() == b.keys(), name
        return a, b
    first, second = load("nms_model_requests", (*identity, "run", "slot", "image_id"))
    a, b = load("nms_model_effects", identity)
    assert len(first) == 14256 and len(a) == 396
    groups = defaultdict(list)
    for key in first:
        groups[key[:len(identity)]].append(key)
    assert a.keys() == groups.keys()
    rows = []
    for key, x in a.items():
        if x["pr"] == "0" or key[-2:] != ("full", "all"):
            continue
        slots = groups[key]
        row = {k: x[k] for k in identity}
        for prefix, data, result in zip(SIDES, (first, second), (x, b[key]), strict=True):
            model_check([data[k] for k in slots], result)
            for field in ("valid", "active", "visible", "decision", "decision2", "strict_loss", "strict_gain"):
                row[prefix + field] = result[field]
            if result["decision"] not in ("invalid", "unstable", "inactive"):
                for field in ("lo", "ratio", "hi"):
                    row[prefix + field] = result[field]
        for field in ("valid", "active", "visible"):
            row[field + "_changes"] = sum(first[k][field] != second[k][field] for k in slots)
        rows.append(row)
    assert Counter(r["config"] for r in rows) == dict(default=35, low=35, limit=35)
    write(out / "nms_detectors.csv", rows)
    write(out / "nms_caps.csv", paired(folder, "nms_cap_effects", "cap phase scope",
                                        "active valid stable decision joint n_lo n_hi old_path new_path", 29))
    write(out / "nms_switches.csv", offset_calls(folder))
    heap = paired(folder, "nms_heap_effects", "mode geometry n phase pr bytes boundary old new",
                  "valid stable ratio lo hi joint_lo joint_hi decision strict old_faults new_faults old_mapped new_mapped",
                  108)
    write(out / "nms_boundary.csv", heap)

