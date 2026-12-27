"""CPU-only integrity and pairing checks shared by both NMS panels."""
from collections import Counter
import re
import numpy as np

from .build import RESULTS
from .design import read
from .nms_design import ARMS, implementation, occupancy
from .nms_source import verify, KERNEL
from .stats import data, flatten_hw


def source(file, settings, seed, bench=False):
    verify()
    rows = data(file)
    assert rows[0]["seed"] == seed
    lib = rows[1]
    assert lib["kind"] == "libs" and lib["torchvision"].split("+")[0] == "0.23.0"
    assert lib["builds"] == read(RESULTS/"nms_builds.csv")
    assert set(q["arm"] for q in lib["builds"]) == set(v for t in KERNEL.values() for v in t) | {"skip","multiply"}
    assert all(q["sm"] == "8.0" and q["flags"] == "-O3 -std=c++17" for q in lib["builds"])
    if bench:
        assert [lib["fragments"]] == read(RESULTS/"nms_parts.csv")
    for key, value in settings.items():
        assert all(r[key] == value for r in rows[1:-1])
    assert all(h["other"] == 0 and h["sm"] == h["mem"] == 1215 for h in flatten_hw(rows))
    parts = []
    for t in rows[2:-1]:
        if t["kind"] == "input":
            parts.append([])
        parts[-1].append(t)
    for block in parts:
        assert block[-1]["kind"] == "end_input"
        assert Counter(t["kind"] for t in block)["end_input"] == 1
    return parts


def details(info, paths, names):
    n = info["n"]
    sizes = info["sizes"]
    assert info["dtype"] == "float32"
    assert 0 <= info["invalid_area"] <= n
    assert sum(sizes) == n and len(sizes) == info["nclasses"] and all(v>0 for v in sizes)
    assert info["occupancy"] == occupancy(sizes)
    assert 0 <= info["kept_ties"] <= info["ties"] <= n
    assert 0 <= info["kept"] <= n and 0 <= info["threshold"] <= 1
    for k in ("boxes","scores","labels","oracle"):
        assert re.fullmatch("[0-9a-f]{64}", info[k])
    assert {implementation(k) for k in names if k != "stock"} == set(paths)
    for label, trace in paths.items():
        unit = ARMS[label]
        route = unit.path(n)
        assert (trace["native"], trace["path"]) == (unit.native, route)
        native_sizes = sizes if route == "loop" else [n] if n else []
        assert trace["sizes"] == native_sizes and trace["calls"] == len(native_sizes)
        alloc = [s*((s+63)//64)*8 for s in native_sizes]
        assert trace["bytes"] == sum(alloc) and trace["max_bytes"] == max(alloc, default=0)
        output(info, trace)


def output(info, val):
    assert val["exact"] == (info["oracle"] == val["indices"])
    if val["exact"]:
        assert val["same_set"] and val["kept"] == info["kept"]


def phase_records(block, phase, names, repeats, inner, warm, info=None):
    assert len(names) == len(set(names))
    items = [q for q in block if q.get("phase") == phase and q["kind"] != "site"]
    before, memory, time, after = items
    assert [t["kind"] for t in items] == ["check", "memory", "time", "check"]
    assert (before["moment"], after["moment"]) == ("before", "after")
    checks = before["checks"], after["checks"]
    for row in (before, after):
        assert set(row["checks"]) == set(names)
        assert row["valid"] == all(k["exact"] for k in row["checks"].values())
        if info:
            for value in row["checks"].values():
                output(info, value)
    assert set(memory["peak"]) == set(time["samples"]) == set(names)
    assert all(0 <= d <= memory["allocated"] for d in memory["peak"].values())
    assert time["inner"] == inner and len(time["order"]) == repeats and time["wall_s"] > 0
    if phase != "mask":
        assert time["warm"] == warm
    assert all(sorted(t) == sorted(names) for t in time["order"])
    for v in time["samples"].values():
        assert len(v) == repeats and np.isfinite(v).all() and min(v)>0
    return checks, memory["peak"], time


def passed(info, paths, checks, label):
    trace = paths.get(implementation(label))
    return bool((not trace or trace["exact"]) and all(d[label]["exact"] for d in checks))


def path_info(paths, label):
    a = paths[implementation(label)]
    return dict(native=a["native"], path=a["path"], calls=a["calls"], mask_bytes=a["bytes"],
                largest_mask=a["max_bytes"], trace_exact=int(a["exact"]), trace_same=int(a["same_set"]))

