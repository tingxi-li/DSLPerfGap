"""Match pilot recordings between devices, keeping changes in timing coverage visible."""
from argparse import ArgumentParser
from collections import Counter
import gzip
import json
import math
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from archive import BASE, REPO, ROOT, RUN, digest, finished, publish
from comparison import read
from progress import write


def scan(path, gpu):
    with gzip.open(path, "rt") as stream:
        rows = [json.loads(line) for line in stream]
    if not rows:
        raise EOFError(f"Empty recording: {path}")
    assert rows[0]["kind"] == "env" and rows[0]["gpu"] == gpu, path
    assert rows[-1]["kind"] == "done" and sum(r["kind"] == "done" for r in rows) == 1, path
    assert all(a["s"] <= b["s"] for a, b in zip(rows, rows[1:])), path
    hw = [r["hw"] for r in rows if "hw" in r]
    assert hw and all(v["other"] == 0 for v in hw), path
    if gpu == "NVIDIA H100 PCIe":
        assert all((v["sm"], v["mem"]) == (825, 1593) for v in hw), path
    batches = []
    intervals = 0
    for r in rows:
        if r["kind"] != "time":
            continue
        samples, order = r["samples"], r["order"]
        assert samples and order and all(sorted(block) == sorted(samples) for block in order), path
        for values in samples.values():
            assert len(values) == len(order) and all(math.isfinite(t) and t > 0 for t in values), path
            intervals += len(values)
        # Include all recorded timing parameters (including per-batch seeds when present).
        keys = {k: v for k, v in r.items() if k not in
                ("s", "samples", "order", "wall_s", "hw", "checks", "valid", "setup_s")}
        batches.append((json.dumps(keys, sort_keys=True), order))
    return dict(seed=rows[0]["seed"], records=len(batches), intervals=intervals, hw=len(hw),
                min_sm=min(s["sm"] for s in hw), max_sm=max(s["sm"] for s in hw),
                file_sha=digest(path)), batches


def reports(folder):
    rows = read(folder / "runs.csv")
    index = {r["file"]: r for r in rows}
    assert len(index) == len(rows) == 649
    return index


def compare(old, new, preview):
    left = reports(old)
    right = {} if preview else reports(new)
    sources = {p.relative_to(old) for p in old.rglob("*.jsonl.gz")}
    targets = {p.relative_to(new) for p in new.rglob("*.jsonl.gz")}
    assert {p.name for p in sources} == set(left) and len(sources) == len(left)
    assert targets <= sources, targets - sources
    if not preview:
        assert targets == sources and set(right) == set(left), sources - targets
        manifest = (new / "SHA256SUMS").read_text().splitlines()
        hashes = {p: sha for sha, p in (line.split("  ", 1) for line in manifest)}
        assert len(manifest) == len(hashes) and hashes["runs.csv"] == digest(new / "runs.csv")
    for path in sorted(targets):
        try:
            h, htimes = scan(new / path, "NVIDIA H100 PCIe")
        except EOFError:
            if preview:
                continue
            raise
        a, atimes = scan(old / path, "NVIDIA A100-SXM4-40GB")
        row = dict(experiment=left[path.name]["experiment"], file=path.as_posix())
        for label, rec, table in (("a100", a, left), ("h100", h, right)):
            if table:
                ref = table[path.name]
                assert ref["experiment"] == row["experiment"]
                assert all(int(ref[k]) == rec[k] for k in ("records", "intervals")), path
            row.update({f"{label}_{k}": v for k, v in rec.items()})
        if not preview:
            assert hashes[path.as_posix()] == h["file_sha"], path
        ak, hk = [tag for tag, _ in atimes], [tag for tag, _ in htimes]
        row.update(seed_match=int(a["seed"] == h["seed"]),
                   common_batches=sum((Counter(ak) & Counter(hk)).values()),
                   same_batch_sequence=int(ak == hk),
                   same_arm_order=int(atimes == htimes) if ak == hk and ak else "")
        yield row


def external(old, new):
    """Re-read all 204 input positions and check the primary pilot rule on each GPU."""
    import numpy as np
    from collections import defaultdict

    # Each 21-pair bootstrap median is the eleventh order statistic. Use the
    # protocol's fixed draw indices on the original measurement order.
    draws = np.random.default_rng(4129).integers(0, 21, (10000, 21))
    matrix = defaultdict(list)
    for row in read(old.parent / "matrix.csv"):
        matrix[row["entry"]].append(row)
    assert len(matrix) == 34 and all(len(v) == 6 for v in matrix.values())
    inputs, prs = [], []
    for entry, cases in matrix.items():
        assert cases[0]["size_rank"] == cases[0]["rows_rank"] == "0"
        prs.append(dict(entry=entry, development=cases[0]["name"]))
        inputs.extend(dict(entry=entry, index=int(r["index"]), workload=r["name"], development=int(i == 0))
                      for i, r in enumerate(cases))
    for label, root in (("a100_", old), ("h100_", new)):
        declarations = {r["entry"]: r for r in read(root / "external_coverage.csv")}
        preferred = {r["entry"]: r for r in read(root / "baseline_checks.csv") if r["mode"] == "preferred"}
        ratios = {(r["entry"], int(r["index"]), int(r["run"]), r["baseline"]): r
                  for r in read(root / "external_timings.csv") if r["valid"] == "True"}
        assert set(declarations) == set(matrix)
        for i, pr in enumerate(prs):
            entry = pr["entry"]
            planned = inputs[i * 6:(i + 1) * 6]
            times = {}
            for run in range(3):
                file = root / "external" / f"{entry.split('/')[1]}-{run}.jsonl.gz"
                with gzip.open(file, "rt") as stream:
                    rows = [json.loads(line) for line in stream]
                assert (rows[1]["entry"], rows[1]["run"]) == (entry, run)
                actual = [r for r in rows if r["kind"] in ("time", "failed")]
                assert len(actual) == 6 and {(t["index"], t["workload"]) for t in actual} == {
                    (t["index"], t["workload"]) for t in planned}
                for t in actual:
                    if t["kind"] == "failed":
                        continue
                    assert len(t["order"]) == 21
                    for arm, checks in t["checks"].items():
                        assert t["valid"][arm] == (len(checks) == 10 and all(c["passed"] for c in checks))
                    times[t["index"], run] = t
            valid = [t for t in times.values() if t["valid"]["target"]]
            compiled = sum(bool(t["valid"].get("compile")) for t in valid)
            eligible = len(valid) == 18
            baseline = ("compile" if compiled == 18 else "direct") if eligible else ""
            spec = declarations[entry]
            assert (spec["eligible"], spec["baseline"], int(spec["direct_valid"]), int(spec["compiled_valid"])) == (
                str(eligible), baseline, len(valid), compiled)
            assert eligible == (entry in preferred)
            pr.update({label + k: v for k, v in dict(recorded=len(times), valid=len(valid), eligible=int(eligible),
                                                     baseline=baseline, speedup="", admit="", harmful="", count="").items()})
            for row in planned:
                trials = [times.get((row["index"], j)) for j in range(3)]
                row[label + "recorded"] = sum(t is not None for t in trials)
                row[label + "target_valid"] = sum(t is not None and t["valid"]["target"] for t in trials)
                row[label + "baseline"] = baseline
                for key in ("ratio0", "ratio1", "lo1", "ratio2", "lo2", "confirmed"):
                    row[label + key] = ""
                if not eligible:
                    continue
                for j, t in enumerate(trials):
                    values = t["samples"]
                    ratio = np.asarray(values["target"]) / np.asarray(values[baseline])
                    row[f"{label}ratio{j}"] = float(np.partition(ratio, 10)[10])
                    ref = ratios[entry, row["index"], j, baseline]
                    assert math.isclose(row[f"{label}ratio{j}"], float(ref["relative"]), abs_tol=5.1e-8)
                    if j:
                        medians = np.partition(ratio[draws], 10, axis=1)[:, 10]
                        row[f"{label}lo{j}"] = float(np.quantile(medians, .025))
                        assert math.isclose(row[f"{label}lo{j}"], float(ref["lo"]), abs_tol=5.1e-8)
                if not row["development"]:
                    row[label + "confirmed"] = int(min(row[label + "lo1"], row[label + "lo2"]) > 1.20)
            if eligible:
                speedup = 1 / planned[0][label + "ratio0"]
                count = sum(row[label + "confirmed"] for row in planned[1:])
                ref = preferred[entry]
                assert (ref["dev_baseline"], ref["admit"], ref["harmful"], int(ref["count"])) == (
                    baseline, str(speedup >= 1.1), str(count > 0), count)
                assert math.isclose(speedup, float(ref["speedup"]), abs_tol=5.1e-8)
                pr.update({label + "speedup": speedup, label + "admit": int(speedup >= 1.1),
                           label + "harmful": int(count > 0), label + "count": count})
    return prs, inputs


def main():
    if not __debug__ or ROOT != RUN / "source" or ROOT == REPO or os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise SystemExit("Use the CPU-only H100 copy environment")
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--preview", action="store_true", help="Read live completed recordings without publishing")
    args = parser.parse_args()
    new = RUN / "early/experiments/pilot/results" if args.preview else BASE / "pilot"
    rows = list(compare(REPO / "experiments/pilot/results", new, args.preview))
    for key in ("a100_records", "h100_records", "common_batches", "a100_intervals", "h100_intervals",
                "h100_hw", "seed_match", "same_batch_sequence", "same_arm_order"):
        print(key, sum(r[key] or 0 for r in rows))
    print("Complete file pairs", len(rows), "without timing", sum(not r["h100_records"] for r in rows))
    if not args.preview:
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "coverage.csv"
            write(path, rows)
            publish(new, [(path, "audit/coverage.csv")], "COVERAGE_SHA256SUMS")
            prs, inputs = external(REPO / "experiments/pilot/results", new)
            panels = [(Path(tmp) / "external.csv", prs), (Path(tmp) / "external_inputs.csv", inputs)]
            for path, data in panels:
                write(path, data)
            logs = [RUN / "logs/pilot" / r["log"] for r in finished("pilot")
                    if r["job"] == "pilot-verify-write-recompute" and r["phase"] == "end"]
            assert logs and "Recomputed 64 summary CSVs, identical to archive" in logs[-1].read_text()
            publish(new, [(path, "audit/" + path.name) for path, _ in panels] +
                    [(logs[-1], "audit/verify.log")], "EXTERNAL_SHA256SUMS")


if __name__ == "__main__":
    main()
