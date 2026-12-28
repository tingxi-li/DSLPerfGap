"""Freeze all Gather policy choices before the full classifier comparison."""
import fcntl
import gzip
from hashlib import sha256
import json
import os
from pathlib import Path
import time

from . import audit
from .primary import read, write

RECEIPT = "bias_choices.json"
EARLY = "bias-before-freeze"


def freeze(private):
    """Called from the staged tree. Nothing from the full runs enters the plan."""
    from experiments.merge.bias_check import plans
    from .archive import confirm
    schedule = read(private / "secondary.csv")
    local = [r for r in schedule if r["series"] == "bias_local"]
    names = sorted({r["name"] for r in local})
    assert len(names) == 16 and len(local) == len(names) * 3
    assert set(names) == {r["name"] for r in schedule if r["series"] == "bias_full"}
    receipt = private / RECEIPT
    raw = private / "source/experiments/merge/results"
    with (private / "bias_choices.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for r in local:
            confirm(raw / r["target"], private, int(r["gpu"]))
        decisions = {}
        for key in names:
            link, chosen, _ = plans(key, root=raw)
            decisions[key] = dict(process_zero=link, choices=chosen)
        if receipt.exists():
            assert json.loads(receipt.read_text())["models"] == decisions
        else:
            item = dict(frozen_ns=time.time_ns(), models=decisions)
            temp = receipt.with_suffix(".tmp")
            temp.write_text(json.dumps(item, sort_keys=True, indent=2) + "\n")
            temp.replace(receipt)
        print("Checked", len(local), "local runs and froze", len(names), "Gather models", flush=True)


def preserve(private, out):
    from .archive import sync
    receipt = private / RECEIPT
    if receipt.is_file():
        sync(receipt, out / RECEIPT)
    source = private / "attempts" / EARLY
    for p in sorted(source.glob("raw/*.jsonl.gz")):
        assert p.samefile(source / "links" / p.name)
        target = out / "history" / EARLY
        sync(p, target / p.name)
        tag = audit.first(p)["board"]["monitor"]
        sync(private / tag, target / tag)
        sync(private / audit.meta(tag), target / audit.meta(tag))


def source(path):
    with gzip.open(path, "rt") as f:
        env, meta, info = [json.loads(next(f)) for _ in range(3)]
    assert env["kind"] == "env" and meta["kind"] == "model" and info["kind"] == "source"
    return env, {k: info[k] for k in ("process_zero", "choices")}


def verify(root, out):
    """Check the data dependency and ordering even in the standard-library replay."""
    receipt = json.loads((root / RECEIPT).read_text())
    plan = receipt["models"]
    assert len(plan) == 16
    freeze_ns = receipt["frozen_ns"]
    active = {r["monitor"]: r for r in read(out / "traces.csv")}
    history = root / "history" / EARLY
    pending = {}
    if history.exists():
        class Monitor:
            def open(self, path):
                return (history / path).open("rb")

            def read(self, path):
                return (history / path).read_bytes()

        for path in sorted(history.glob("*.jsonl.gz")):
            record = audit.record(path, history, (root / "revision.txt").read_text().strip())
            tag = record["monitor"]
            assert tag not in active
            trial = audit.monitor(Monitor(), tag, [record])
            assert trial["end_ns"] < freeze_ns
            pending[path.name] = tag
    rows = []
    for key in sorted(plan):
        for run in range(3):
            name = f"{key}-{run}.jsonl.gz"
            full = root / "merge/bias_full" / name
            local = root / "merge/bias_local" / name
            original = audit.first(local)
            item = active[original["board"]["monitor"]]
            current, decision = source(full)
            assert decision == plan[key]
            assert decision["choices"].keys() == {"fp16", "fp32"}
            assert all(v["model"] == key and v["dtype"] == k for k, v in decision["choices"].items())
            if run == 0:
                assert sha256(local.read_bytes()).hexdigest() == decision["process_zero"]
            tag = current["board"]["monitor"]
            launched = active[tag]
            assert int(item["end_ns"]) < freeze_ns < int(launched["start_ns"])
            early = pending.pop(name, "")
            if early:
                old, prior = source(history / name)
                assert prior == decision and old["seed"] == current["seed"] and old["digest"] == current["digest"]
                assert old["board"]["uuid"] == current["board"]["uuid"] and old["board"]["monitor"] == early
            rows.append(dict(model=key, run=run, local_gpu=item["gpu"], local_end_ns=item["end_ns"],
                             frozen_ns=freeze_ns, full_gpu=launched["gpu"], full_start_ns=launched["start_ns"],
                             process_zero=decision["process_zero"], superseded=early, monitor=tag))
    assert not pending and len(rows) == 48
    write(out / "bias_freeze.csv", rows)


if __name__ == "__main__":
    freeze(Path(os.environ["ADA_ROOT"]).resolve())

