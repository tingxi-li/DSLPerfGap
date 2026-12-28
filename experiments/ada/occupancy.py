"""SM89-specific 3-to-2 block control. Reuse the original capture, timing and numerical tests."""
from argparse import ArgumentParser
from math import ceil
import os
from pathlib import Path
import re
from unittest.mock import patch

from experiments.merge.build import HERE, RESULTS
from experiments.merge.residency_design import GROUPS, ROWS, check, schedule, seed

NAME = "ada_residency"
DRY = HERE / "attempts" / (NAME + "_preflight")
ARM = {
    "old": ("old", None), "aa": ("old", None), "cap": ("cap", None), "copy": ("cap", None),
    "new": ("new", None), "minus": ("new", -1), "three": ("new", 0), "twin": ("new", 0),
    "two": ("new", 1), "pair": ("new", 1), "low": ("cap", 0), "replica": ("cap", 0),
    "high": ("cap", 1),
}
COMPARE = {
    "total": ("new", "old", "aa"), "launch": ("cap", "old", "aa"),
    "declaration": ("new", "cap", "copy"), "below": ("minus", "three", "twin"),
    "restrict": ("two", "three", "twin"), "placebo": ("high", "low", "replica"),
    "before": ("low", "three", "twin"), "after": ("high", "two", "pair"),
}


def design(q):
    item = {k: v for k, v in q.items() if k not in ("waves3", "waves4", "extra")}
    a, b = [ceil(q["m"] / (142 * count)) for count in (2, 3)]
    return dict(item, waves2=a, waves3=b, extra=int(a > b))


def validate(q, records, nodes, cutoff, lookup):
    assert cutoff > 1 and nodes.keys() == records.keys() == ARM.keys()
    for label, (tag, offset) in ARM.items():
        src = "landed" if tag == "new" else "prior"
        binary = lookup[src, q["dtype"], 2, 0]
        threads = 1024 if tag == "old" else 512
        limit = 1 if threads == 1024 else 3 if tag == "new" and offset != 1 else 2
        space = 0 if offset is None else cutoff + offset
        v = records[label]
        assert (v["active"], v["threads"], v["dynamic"]) == (limit, threads, space)
        assert v["registers"] == int(binary["registers"]) == (40 if tag == "new" else 41)
        assert v["max_threads"] == (512 if tag == "new" else 1024)
        assert v["static_shared"] >= 0 and v["max_dynamic"] >= cutoff + 1
        assert v["identical"] and len(v["sizes"]) == 10 and re.fullmatch("[a-f0-9]{64}", v["args"])
        graph = nodes[label]
        assert len(graph) == 1 + q["ordered"]
        assert all(t["status"] == 0 and t["grid"] == [q["m"], 1, 1] for t in graph)
        selected, = [t for t in graph if t["kernel"] == binary["name"]]
        assert selected["block"] == [threads, 1, 1] and selected["shared"] == space
        if q["ordered"]:
            sort, = [t for t in graph if t["kernel"] == lookup[src, q["dtype"], 2, 32]["name"]]
            assert sort["block"] == [16, 1, 1] and sort["shared"] == 0
    for field in ("static_shared", "preference"):
        assert len({t[field] for t in records.values()}) == 1


def device(info):
    assert (info["sm"], info["max_threads"], info["max_blocks"]) == (142, 1536, 24)
    assert info["registers"] == 65536 and info["shared"] > 0


def commission(values):
    from experiments.merge.bounds_call import Pair
    from experiments.merge.residency import capture
    from experiments.merge.residency_driver import attributes, capacity, edit, function, read_node, selection
    from experiments.pilot.common import sync_time
    probe = Pair(values[:5], dict(m=5, k=32, ordered=0), "new")
    graph = capture(probe)
    node = read_node(selection(graph))
    assert tuple(node.block) == (512, 1, 1) and not node.shared
    fn = function(node)
    low, high = 0, attributes(fn)["max_dynamic"]
    assert capacity(fn, 512, low) == 3 and capacity(fn, 512, high) < 3
    while high > low + 1:
        mid = (low + high) // 2
        if capacity(fn, 512, mid) == 3:
            low = mid
        else:
            high = mid
    assert low > 1 and [capacity(fn, 512, i) for i in (low - 1, low, high)] == [3, 3, 2]
    info = edit(graph, low)
    graph.instantiate()
    graph.replay()
    sync_time()
    assert probe.safe()
    return low, info


def run(group, trial):
    import torch
    from experiments.merge import residency as base
    from experiments.merge.residency_driver import gpu
    from experiments.pilot.common import session, telemetry
    from .occupancy_report import parse
    assert HERE.parents[1] == Path(os.environ["ADA_ROOT"]).resolve() / "source"
    assert len(check()) == 288 and all(ARM[b] == ARM[c] for _, b, c in COMPARE.values())
    if trial != 3:
        assert len(list(parse(RESULTS, group, 3))) == 72
    folder = DRY if trial == 3 else RESULTS / NAME
    code = [*(HERE / t for t in base.FILES), Path(__file__).resolve(), Path(__file__).with_name("ADA_RESIDENCY.md")]
    builds = base.libraries(local=True)
    codes = base.read(RESULTS / "bounds_machine.csv")
    lut = base.machine(codes)
    with torch.inference_mode(), session(folder / f"{group}-{trial}.jsonl.gz", seed(group, trial), code) as log:
        state = gpu()
        device(state)
        dtype, n = GROUPS[group]
        x = base.make(dict(shape=f"{max(ROWS)}x{n}", count=max(ROWS) * n, dtype=dtype), seed(group, trial) + 795612303)
        initial = base.signature([x])
        d, meta = commission(x)
        log.write("panel", group=group, run=trial, smoke=trial == 3, builds=builds, codes=codes, device=state,
                  cutoff=d, meta=meta, flat=initial, study=NAME)
        print(group, trial, "D", d, flush=True)
        # Inject only the new arm definitions and launch assertions in this worker.
        with patch.multiple(base, ARMS=ARM, validate=validate):
            for j, entry in enumerate(schedule(group, trial)):
                q = design(entry)
                log.tags = dict(pos=j, index=q["index"], group=group, run=trial)
                print(group, trial, j, q["shape"], q["ordered"], flush=True)
                base.measure(log, q, x[:q["m"]], d, lut, trial == 3)
        log.tags = {}
        last = base.signature([x])
        assert last == initial
        log.write("complete", count=72, flat=last, hw=telemetry())
    assert len(list(parse(RESULTS, group, trial))) == 72


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--group", choices=GROUPS, required=True)
    p.add_argument("--run", type=int, choices=range(4), required=True)
    args = p.parse_args()
    run(args.group, args.run)
