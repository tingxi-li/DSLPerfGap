"""Validate the CPU-visible record, preflight all four, then use fresh processes."""
from argparse import ArgumentParser
from collections import Counter
from datetime import datetime, timezone
from math import prod
from random import Random
import re
import subprocess
import sys

import numpy as np

from .audit import source
from .bags_design import dispatch, geometry
from .bags_source import digest
from .build import RESULTS
from .design import read
from .mapping_design import (BLOCKS, DRY, LANE, OUT, PRS, SCOPES, arms, config, design,
                             seed, timing_order, verify)
from .stats import data, flatten_hw

HISTORY = {43354: "lanes_builds", 6835: "bags_builds", 11053: "ort_builds", 6998: "segments_builds"}
REQUIRED = {43354: "compute_cuda_kernel", 6835: "bounds_check_indices_kernel",
            11053: "_TileMemcpyKernel", 6998: "_segment_sum_csr_cuda_kernel"}


def select(t, arm, nodes):
    pr, m, length = t["pr"], t["m"], t["length"]
    assert nodes and all(v["kind"] in (0, 2) for v in nodes)
    if pr == 11053 and arm in ("old", "aa"):
        assert len(nodes) == 1 and "Tile" in nodes[0]["kernel"]
        return nodes[0]
    k, = (v for v in nodes if REQUIRED[pr] in v.get("kernel", ""))
    assert k["kind"] == k["status"] == 0
    if pr in (43354, 11053):
        assert len(nodes) == 1
    if arm in arms(pr)[3:]:
        cfg = config(t, arm)
        assert k["grid"] == cfg["grid"] and k["block"] == cfg["block"], (t, arm, k)
    elif pr == 43354:
        threads = 32 if arm == "new" else 1
        assert k["grid"] == [min(m * threads // 512, 2048), 1, 1] and k["block"] == [512, 1, 1]
    elif pr == 11053:
        assert k["grid"] == [m, 1, 1] and k["block"] == [256, 1, 1]
    elif pr == 6835:
        choices = dispatch(m, t["work"], 64)
        assert choices["new"] == "thread"
        expect = geometry(dict(choices, bags=m), arm)
        assert (k["grid"], k["block"]) == expect
        assert ("thread_per_bag" in k["kernel"]) == (arm == "new")
    else:
        y = min((length + 15) // 16, 4096 // m) if arm == "new" else 1
        assert k["grid"] == [m, y, 1] and k["block"] == [256, 1, 1]
    if pr == 6998:
        assert len(nodes) == 1 + (arm not in ("old", "aa"))
    return k


def trace(t, v):
    cfg = config(t, v["arm"])
    count = prod(cfg["grid"])
    assert len(v["ids"]) == len(v["pattern_id"]) == count and min(v["ids"]) >= 0
    obs = np.empty((count, 257), dtype="<i4")
    obs[:, 0] = v["ids"]
    obs[:, 1:] = np.asarray(v["patterns"], dtype="<i4")[v["pattern_id"]]
    assert v["trace_sha"] == digest(obs.tobytes())
    expected = np.zeros_like(obs[:, 1:])
    if t["pr"] in LANE:
        expected[:, np.arange(256) % cfg["width"] < t["length"]] = cfg["loop"]
    else:
        expected[:cfg["active"]] = cfg["loop"]
    assert np.array_equal(obs[:, 1:], expected)
    assert v["valid"] and v["participants"] == cfg["participants"]
    assert v["useful_blocks"] == cfg["active"] and v["elements"] == cfg["elements"]
    assert len(set(v["ids"][:cfg["active"]])) == v["useful_sms"] <= 108


def checked(pr, r, root=RESULTS):
    verify()
    folder = DRY if r == 3 else root / "mapping"
    log = data(folder / f"{pr}-{r}.jsonl.gz")
    assert log[0]["seed"] == seed(pr, r) and log[-1]["allocated"] > 0
    assert all(source(k, h) for k, h in log[0]["digest"].items())
    assert log[0]["gpu"] == "NVIDIA A100-SXM4-40GB" and log[1]["sm_count"] == 108
    assert all(x["other"] == 0 and x["sm"] == x["mem"] == 1215 for x in flatten_hw(log))
    for tag, name in [("history", HISTORY[pr]), ("controls", "mapping_builds")]:
        assert log[1][tag] == [x for x in read(root / (name + ".csv")) if int(x["pr"]) == pr]
    n, names = len(design(pr)), arms(pr)
    scopes = () if r == 3 else SCOPES
    assert Counter(v["kind"] for v in log) == dict(
        env=1, build=1, setup=n, check=n * (1 + len(scopes)), trace=n * (len(names) - 3),
        finish=1, done=1, **({"time": len(scopes)} if scopes else {}))
    assert log[-2]["count"] == n and all(v.get("valid", True) for v in log)
    assert all(x["s"] <= y["s"] for x, y in zip(log, log[1:]))
    cells = {t["index"]: t for t in design(pr)}
    seen, traces, checks, timings, hashes = {}, {}, set(), {}, {}
    for v in log:
        if v["kind"] == "setup":
            t = v["case"]
            i = t["index"]
            assert t == cells[i] and i not in seen
            assert all(re.fullmatch("[a-f0-9]{64}", x) for x in [v["reference"], *v["inputs"]])
            if pr in (11053, 6998, 6835):
                h = v["reference"] if pr == 11053 else v["inputs"][0]
                assert hashes.setdefault(t["work"], h) == h
            assert set(v["nodes"]) == set(v["output"]) == set(names)
            assert all(x > 0 and x % 128 == 0 for x in v["output"].values())
            assert len({v["output"][k] for k in names[3:]}) == 1
            assert v["probes"] == (dict.fromkeys(names, 3) if r == 3 and pr == 6835 else {})
            launch = {a: select(t, a, nodes) for a, nodes in v["nodes"].items()}
            assert launch["old"] == launch["aa"]
            assert len({(launch[a]["kernel"], launch[a]["shared"]) for a in names[3:]}) == 1
            seen[i] = v
        elif v["kind"] == "trace":
            i, a = v["index"], v["arm"]
            assert (i, a) not in traces and i in seen
            trace(cells[i], v)
            traces[i, a] = v
        elif v["kind"] == "time":
            scope = v["phase"]
            assert scope in scopes and scope not in timings
            assert v["order"] == timing_order(pr, r, scope) and v["wall_s"] > 0
            assert set(v["samples"]) == set(v["order"][0])
            assert all(len(ts) == BLOCKS and all(0 < x < 1e9 for x in ts) for ts in v["samples"].values())
            timings[scope] = v["samples"]
        elif v["kind"] == "check":
            assert v["count"] == len(names)
            checks.add((v["index"], v["phase"]))
    assert checks == {(i, tag) for i in cells for tag in (*scopes, "trace")}
    assert set(seen) == set(cells) and set(timings) == set(scopes)
    assert set(traces) == {(i, a) for i in cells for a in names[3:]}
    return seen, traces, timings


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--smoke", action="store_true")
    cli.add_argument("--check", action="store_true")
    opt = cli.parse_args()
    for r in ((3,) if opt.smoke else (0, 1, 2)):
        order = list(PRS)
        Random(911291 + r).shuffle(order)
        for pr in order:
            folder = DRY if r == 3 else OUT
            if r != 3:
                checked(pr, 3)
            print("BEGIN", pr, r, datetime.now(timezone.utc).isoformat(), flush=True)
            if not opt.check and not (folder / f"{pr}-{r}.jsonl.gz").exists():
                subprocess.run([sys.executable, "-u", "-m", "experiments.merge.mapping",
                                "--pr", str(pr), "--run", str(r), "--out", str(folder)], check=True)
            records, traces, _ = checked(pr, r)
            print("END", pr, r, len(records), len(traces), flush=True)


if __name__ == "__main__":
    main()
