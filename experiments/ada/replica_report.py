"""Compare primary decisions across four complete Ada board schedules without pooling samples."""
from argparse import ArgumentParser
from collections import Counter
from decimal import Decimal
from pathlib import Path
from tempfile import TemporaryDirectory

from .alignment import check_file, verify_scan
from .audit import first
from .primary import ARMS, BASE, HERE, LOW, N, PROBES, contents, probe_status, read, rebuild, totals, write

BOARDS = range(4)


def fill(root, gpu, view, plan):
    """Construct each physical board's data by linking the original slot and the three new slots."""
    trace = []
    expected = set()
    extra = root / "replicas" / f"gpu{gpu}"
    devices = set()
    for q in plan:
        name = q["target"]
        initial = gpu == int(q["gpu"])
        original = root / "merge" / name
        file = original if initial else extra / name
        row = dict(gpu=gpu, target=name, first=int(initial))
        if not file.is_file():
            assert q["series"] in ("B", "D", "F") and q["stage"] != "probe", file
            check = view / PROBES[q["series"]] / f'{q["name"]}-0.jsonl.gz'
            env, records = contents(check)
            assert records and all(probe_status(v) != "ok" for v in records.values())
            trace.append(dict(row, status="no_valid_probe", uuid=env["board"]["uuid"]))
            continue
        if not initial:
            expected.add(file)
        env = first(file)
        board = env["board"]
        assert board["index"] == gpu and board["sm_target"] == 675 and board["arch"] == "sm_89"
        devices.add(board["uuid"])
        label = view / name
        label.parent.mkdir(exist_ok=True, parents=True)
        label.symlink_to(file)
        if original.is_file():
            source = first(original)
            assert source["seed"] == env["seed"] and source["digest"] == env["digest"]
            assert (source["board"]["monitor"] == board["monitor"]) == initial
        trace.append(dict(row, status="recorded", uuid=board["uuid"]))
    assert len(devices) == 1
    assert set(extra.glob("*/*.jsonl.gz")) == expected
    return trace


def schedules(view, gpu, raw):
    """Independently match every trial to both references, including Ada-only trials."""
    for arm in ARMS.values():
        for file in sorted((view / arm).glob("*.jsonl.gz")):
            name = file.relative_to(view)
            row = check_file(view, name)
            assert row["gpu"] == gpu and row["same_row_order"] != 0
            assert not row["different_order"] or row["scan_path_changes"], name
            # The A100 comparison alone misses six Ada-only trial files,
            # and can miss phase permutations caused by a different early return.
            pair = check_file(view, name, reference_root=raw)
            initial = first(raw / name)["board"]["index"] if pair["has_reference"] else ""
            assert pair["same_row_order"] != 0, name
            assert not pair["different_order"] or pair["scan_path_changes"], name
            assert pair["hashes"] == pair["equal_hashes"], name
            if pair["hashes"] or row["hashes"]:
                assert len(contents(raw / name)[1]) == pair["common_rows"] == len(contents(file)[1]), name
            row.update(initial_gpu=initial, initial_only=pair["a100_only"], replay_only=pair["ada_only"])
            for key in ("shared", "same_order", "different_order", "common_rows", "hashes", "equal_hashes",
                        "fixed_case", "scan_path_changes", "same_row_order"):
                row["vs_initial_" + key] = pair[key]
            yield row


def scan_paths(view, column, rows):
    """Keep the #18362 diagnostic's early exits separate from changes in trial assignment."""
    for run in range(3):
        relative = f"ggml/18362-{run}.jsonl.gz"
        source, records = contents(view / relative)
        route = verify_scan(source["seed"], records)
        for position, ((_, index), step) in enumerate(zip(records, route, strict=True)):
            fixed = dict(path=relative, run=run, position=position, index=index, seed=source["seed"])
            row = rows.setdefault((run, position), fixed.copy())
            assert fixed.items() <= row.items() and column not in row
            row[column] = step
            if column == "initial_ada":
                row["first_gpu"] = source["board"]["index"]


def lower_pair(samples):
    """Identify the recorded block at the lower rank, preserving the original float rule."""
    pairs = list(zip(samples["old"], samples["new"], strict=True))
    assert len(pairs) == N
    ranked = sorted((new / old, i, old, new) for i, (old, new) in enumerate(pairs))
    lo, block, old, new = ranked[LOW - 1]
    above = sum(x[0] > 1.2 for x in ranked)
    assert (above > N - LOW) == (lo > 1.2)
    # An independent count treats the decimal microseconds in the file as exact.
    decimal_above = sum(5 * Decimal(str(b)) > 6 * Decimal(str(a)) for a, b in pairs)
    return dict(block=block, old_us=old, new_us=new, lo=lo, above=above, decimal_above=decimal_above)


def evidence(root, out):
    """Trace every disputed loss to both raw trials and their accepted guard sessions."""
    keys = {(r["url"], r["index"]): r for r in read(out / "ada_workloads.csv") if r["selected"] == "1"}
    files = {r["path"]: r for r in read(out / "records.csv")}
    sessions = {r["monitor"]: r for r in read(out / "traces.csv")}
    rows = []
    for q in read(out / "replica_inputs.csv"):
        if q["frozen"] != "1" or not 0 < int(q["loss"]) < len(BOARDS):
            continue
        base = keys[q["url"], q["index"]]
        for g in BOARDS:
            lows = []
            for run in (1, 2):
                name = base[f"log{run}"]
                initial = files["merge/" + name]["gpu"] == str(g)
                path = ("merge/" if initial else f"replicas/gpu{g}/") + name
                record = files[path]
                trace = sessions[record["monitor"]]
                env, cases = contents(root / path)
                assert env["board"]["monitor"] == trace["monitor"] and trace["foreign_compute"] == "0"
                assert trace["gpu"] == record["gpu"] == str(g)
                events = cases[base["identifier"], q["index"]]
                t, = [e for e in events if e["kind"] == "time" and base["phase"] in ("original", e["phase"])]
                stats = lower_pair(t["samples"])
                assert stats["lo"] == float(q[f"lo{run}_gpu{g}"])
                lows.append(stats["lo"])
                fields = ("monitor", "start_ns", "end_ns", "samples", "busy_samples", "temp_max", "foreign_compute")
                rows.append(dict(url=q["url"], pr=q["pr"], index=q["index"], gpu=g, first=int(initial),
                                 run=run, phase=t["phase"], ada=q[f"label{g}"], a100=q["a100"], **stats,
                                 path=path, **{k: trace[k] for k in fields}))
            assert (min(lows) > 1.2) == (q[f"label{g}"] == "loss")
    if rows:
        write(out / "replica_boundaries.csv", rows)


def tally(baseline, results, dest):
    original, reference = baseline
    decisions, inputs, summary = [], [], []
    for url, card in original.items():
        observed = [result[0][url] for result in results]
        t = dict(frame=card["frame"], pr=card["pr"], url=url, op=card["op"], a100=card["state"])
        for g, v in enumerate(observed):
            t[f"state{g}"] = v["state"]
        t.update(eligible=sum(v["eligible"] for v in observed), admitted=sum(v["admitted"] for v in observed),
                 confirmed=sum(v["confirmed"] == 1 for v in observed),
                 unanimous=int(len({v["state"] for v in observed}) == 1))
        decisions.append(t)
    common = []
    overlaps = Counter()
    for key, q in reference.items():
        if q["dev"] == "1" or q["selected"] != "1":
            continue
        cells = [r[1][key] for r in results]
        t = dict(frame=q["frame"], pr=q["pr"], index=q["index"], url=q["url"], a100=q["raw_label"],
                 frozen=int(q["admitted"] and all(x["eligible"] for x in cells)))
        for g, x in enumerate(cells):
            t[f"label{g}"] = x["raw_label"]
            for field in ("ratio1", "ratio2", "lo1", "hi1", "lo2", "hi2"):
                t[f"{field}_gpu{g}"] = x.get(field, "")
        if t["frozen"]:
            common.append(key)
            labels = Counter(c["raw_label"] for c in cells)
            assert labels.keys() <= {"gain", "loss", "other"}
            t.update(loss=labels["loss"], gain=labels["gain"], other=labels["other"],
                     unanimous=int(len(labels) == 1),
                     reversal=int((q["raw_label"] == "loss" and labels["gain"] == 4) or
                                  (q["raw_label"] == "gain" and labels["loss"] == 4)))
            overlaps[t["a100"], t["loss"], t["gain"]] += 1
        inputs.append(t)
    assert len(decisions) == 174 and len(results) == 4
    for gpu, result in enumerate(results):
        own = [q for q in result[1].values() if q["in_denominator"]]
        summary.append(totals(f"gpu{gpu}_own", own))
    for tag, data in zip(("a100", "gpu0", "gpu1", "gpu2", "gpu3"), (baseline, *results), strict=True):
        summary.append(totals(f"{tag}_frozen_all", [data[1][k] for k in common]))
    write(dest / "replica_summary.csv", summary)
    write(dest / "replica_changes.csv", decisions)
    write(dest / "replica_inputs.csv", inputs)
    write(dest / "replica_agreement.csv", [
        dict(a100=x, ada_loss=y, ada_gain=z, ada_other=4-y-z, count=n)
        for (x,y,z),n in sorted(overlaps.items())])
    print("Unanimous PR decisions", sum(v["unanimous"] for v in decisions), "/", len(decisions),
          "identical input labels", sum(v.get("unanimous", 0) for v in inputs), "/", len(common))


def verify(root, dest, baseline=None):
    root = root.resolve()
    plan = [q for q in read(root / "tables/schedule.csv") if q["queue"] == "primary"]
    # Preflight rows must be linked before the gated trials.
    plan.sort(key=lambda q: q["stage"] != "probe")
    assert len(plan) == len({q["target"] for q in plan}) == 524
    traces, alignment, results = [], [], []
    scan = {}
    scan_paths(BASE, "a100", scan)
    scan_paths(root / "merge", "initial_ada", scan)
    for g in BOARDS:
        with TemporaryDirectory() as tmp:
            view = Path(tmp)
            traces.extend(fill(root, g, view, plan))
            scan_paths(view, f"gpu{g}", scan)
            alignment.extend(schedules(view, g, root / "merge"))
            results.append(rebuild(view))
    assert len({r["uuid"] for r in traces}) == 4
    assert sum(r["first"] for r in traces) == len(plan)
    assert len(scan) == 78 and all(r["initial_ada"] == r[f"gpu{r['first_gpu']}"] for r in scan.values())
    write(dest / "replica_scan.csv", scan.values())
    write(dest / "replica_schedule.csv", traces)
    write(dest / "replica_alignment.csv", alignment)
    tally(baseline or rebuild(BASE, historical=True), results, dest)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=HERE / "results")
    p.add_argument("--out", type=Path, default=HERE / "results/tables")
    args = p.parse_args()
    if not __debug__ or args.out.resolve().is_relative_to(BASE.resolve()):
        p.error("Enable assertions and leave the A100 archive untouched")
    verify(args.root, args.out)
