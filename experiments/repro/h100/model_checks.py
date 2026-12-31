"""Check the 195 model workers' numerical flags independently of their exit codes."""
from collections import Counter
import gzip
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from archive import BASE, REPO, ROOT, RUN, digest, publish
from comparison import read
from progress import snapshot_lock, write


def flags(study, rec):
    if study in ("air", "air_model"):
        result = {"pair": rec["pair"]["passed"], "reference": rec["reference"]["passed"]}
        if study == "air_model":
            result["same_logits"] = rec["same_logits"]
    else:
        result = {"passed": rec["passed"]}
    assert all(type(v) is bool for v in result.values())
    return result


def inventory(path):
    rows = read(path)
    result = {t["arm"] + "/" + t["job"]: t for t in rows}
    assert len(rows) == len(result)
    return result


def scan(folder, board, key, meta, issues):
    path = folder / (key + ".jsonl.gz")
    assert digest(path) == meta["file_sha"]
    counts = Counter()
    with gzip.open(path, "rt") as f:
        env = json.loads(next(f))
        assert env["kind"] == "env" and env["gpu"] == board
        assert str(env["seed"]) == meta["seed"]
        for lineno, line in enumerate(f, 2):
            t = json.loads(line)
            if t["kind"] != "check":
                continue
            tests = flags(meta["arm"], t)
            failed = [k for k, v in tests.items() if not v]
            counts["checks"] += 1
            if failed:
                counts["rejected"] += 1
                issues.append(dict(board=board, file=key, line=lineno, run=t["run"],
                                   phase=t.get("phase", ""), arm=t.get("arm", ""),
                                   failed=" ".join(failed), file_sha=meta["file_sha"]))
    assert t["kind"] == "done" and counts["checks"] == int(meta["n_checks"])
    return counts


def reports(h100, temp):
    a100 = REPO / "experiments/merge"
    workers = [r for r in read(h100 / "audit/workers.csv") if r["group"] == "models"]
    new = inventory(h100 / "audit/inventory.csv")
    assert len(workers) == len({r["file"] for r in workers}) == 195
    old = inventory(a100 / "results/tables/inventory.csv")
    issues, rows = [], []
    for worker in workers:
        assert worker["state"] == "complete" and worker["exit"] == "0", worker
        key = worker["file"]
        assert old[key]["seed"] == new[key]["seed"]
        row = dict(study=new[key]["arm"], file=key, run=worker["run"], seed=new[key]["seed"])
        for name, folder, board, meta in (("a100", a100, "NVIDIA A100-SXM4-40GB", old[key]),
                                           ("h100", h100, "NVIDIA H100 PCIe", new[key])):
            counts = scan(folder / "results", board, key, meta, issues)
            row[name + "_checks"] = counts["checks"]
            row[name + "_rejected"] = counts["rejected"]
        rows.append(row)
    for name in ("a100", "h100"):
        total = sum(t[name + "_checks"] for t in rows)
        rejected = Counter()
        for t in rows:
            if t[name + "_rejected"]:
                rejected[t["study"]] += t[name + "_rejected"]
        print(name, total, "checks,", sum(rejected.values()), "rejected", dict(rejected))
    files = []
    for name, values in (("model_checks", rows), ("model_check_issues", issues)):
        if values:
            target = temp / (name + ".csv")
            write(target, values)
            files.append((target, "audit/" + target.name))
    return files


def main():
    if not __debug__ or ROOT != RUN / "source" or ROOT == REPO or os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise SystemExit("Use the CPU-only H100 copy environment")
    h100 = BASE / "merge"
    with TemporaryDirectory(prefix="h100-numeric-") as tmp:
        with snapshot_lock():
            files = reports(h100, Path(tmp))
        with snapshot_lock(write=True):
            publish(h100, files, "MODEL_CHECKS_SHA256SUMS")


if __name__ == "__main__":
    main()
