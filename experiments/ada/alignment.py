"""Audit primary schedules and planned inputs before comparing effect sizes."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from pathlib import Path
from random import Random

from .primary import ARMS, BASE, HERE, PREVIOUS, contents, read, write


def cases(records):
    values = {}
    for key, group in records.items():
        values[key] = {event["phase"]: event for event in group if event["kind"] == "time"}
        assert len(values[key]) == sum(t["kind"] == "time" for t in group)
    return values


def same(a, b, fields):
    return all(a.get(k) == b.get(k) for k in fields)


def digest(row):
    if "hashes" in row:
        return row["hashes"]
    return row.get("meta", {}).get("input")


def verify_scan(seed, records):
    """Replay ggml.benchmark's RNG including early returns on incorrect scan outputs."""
    rng = Random(seed)

    def draw(arms):
        arms = list(arms)
        rng.shuffle(arms)
        return arms

    draw(("old", "new"))
    order = [0, *draw(range(1, 17)), *draw(range(17, 26))]
    assert list(records) == [("18362", str(i)) for i in order]
    path = []
    for events in records.values():
        arms = ("old", "aa", "new")
        draw(arms)
        checks = [t for t in events if t["kind"] == "check"]
        times = [t for t in events if t["kind"] == "time"]
        assert checks[0]["stage"] == "initial"
        if not checks[0]["valid"]:
            assert not times and len(checks) == 1
            path.append("initial")
            continue
        calls = {"direct": arms, "graph": draw(arms)}
        assert checks[1]["stage"] == "captured"
        if not checks[1]["valid"]:
            assert not times and len(checks) == 2
            path.append("replay")
            continue
        path.append("timed")
        phases = draw(calls)
        assert [t["phase"] for t in times] == phases
        for t in times:
            names = calls[t["phase"]]
            assert t["order"] == [draw(names) for _ in range(31)]
            for _ in range(3):
                draw(names)
    return path


def check_file(raw, relative, *, reference_root=BASE):
    """Compare a trial with its A100 record or with the initial Ada slot."""
    start, records = contents(raw / relative)
    reference = reference_root / relative
    assert start["board"]["arch"] == "sm_89" and start["board"]["sm_target"] == 675
    old = {}
    if reference.is_file():
        prior, old = contents(reference)
        assert start["seed"] == prior["seed"], relative
    diagnostic = relative.parent.name == "ggml" and relative.name.startswith("18362-")
    if diagnostic:
        first = verify_scan(prior["seed"], old)
        second = verify_scan(start["seed"], records)
    ada_time = cases(records)
    old_time = cases(old)
    tests = Counter()
    for key in set(records) | set(old):
        a = old_time.get(key, {})
        b = ada_time.get(key, {})
        for mode in a.keys() | b.keys():
            if mode not in a or mode not in b:
                tests["ada_only" if mode in b else "a100_only"] += 1
                continue
            x, y = a[mode], b[mode]
            assert same(x, y, ["seed", "workload", "inner", "prep", "restore", "batch", "run"])
            assert {k: len(z) for k, z in x["samples"].items()} == {k: len(z) for k, z in y["samples"].items()}
            tests["shared"] += 1
            if x["order"] == y["order"]:
                tests["same_order"] += 1
            else:
                tests["different_order"] += 1
        if key in records and key in old:
            before = [t for t in old[key] if t["kind"] == "case"]
            after = [t for t in records[key] if t["kind"] == "case"]
            assert len(before) == len(after), (relative, key)
            for x, y in zip(before, after, strict=True):
                assert same(x, y, ["params", "draw", "input_seed", "run", "pos", "position"]), (relative, key)
                tests["fixed_case"] += 1
                assert (digest(x) is None) == (digest(y) is None)
                if digest(x) is not None:
                    tests["hashes"] += 1
                    tests["equal_hashes"] += int(digest(x) == digest(y))
    matched = set(old) & set(records)
    seq = [k for k in records if k in matched] == [k for k in old if k in matched]
    return dict(path=str(relative), gpu=start["board"]["index"], uuid=start["board"]["uuid"],
                diagnostic=int(diagnostic), scan_path_changes=sum(a != b for a,b in zip(first,second)) if diagnostic else "",
                has_reference=int(reference.is_file()), seed=start["seed"], common_rows=len(matched),
                same_row_order=int(seq) if matched else "", **{name: tests[name] for name in (
                    "fixed_case", "hashes", "equal_hashes", "shared", "same_order", "different_order",
                    "a100_only", "ada_only")})


def grouped_trial(raw, name):
    """Q and T must retain their per-block permutations after an infeasible launch."""
    baseline, before = contents(BASE / name)
    env, after = contents(raw / name)
    assert baseline["seed"] == env["seed"] and list(before) == list(after), name
    study = name.parent.name
    source = name.name.split("-")[0]
    assert study in ("chain", "predecessor")
    expected = 1 if study == "chain" else 4
    for key, events in after.items():
        initial = before[key]
        first, current = initial[0], events[0]
        assert current["kind"] == first["kind"] == "case"
        assert same(current, first, ("q", "draw", "run", "position", "capture", "phases")), (name, key)
        old = [v for v in initial if v["kind"] == "time"]
        new = [v for v in events if v["kind"] == "time"]
        assert len(old) == expected and len(new) in (0, expected)
        for a, b in zip(old, new):
            assert a.get("phase") == b.get("phase") and a["order"] == b["order"], (name, key)
            assert len(b["order"]) == 31
        row = dict(study=study, source=source, pr=key[0], index=key[1], run=current["run"],
                   position=current["position"], same_payload=int(first["payload"] == current["payload"]),
                   matched_timing_plans=len(new), matched_blocks=sum(len(e["order"]) for e in new),
                   valid=int(events[-1]["valid"]), unavailable=0)
        if events[1]["kind"] == "unavailable":
            assert source == "lm" and not new and not row["valid"]
            assert [e["kind"] for e in events] == ["case", "unavailable", "finish"]
            arm = events[1]["arm"]
            _, primary = contents(raw / source / f'{key[0]}-{current["run"]}.jsonl.gz')
            case, blocked, finish = primary[key]
            assert case["meta"] == current["payload"]["meta"] and case["draw"] == current["draw"]
            assert blocked["kind"] == "unavailable" and not finish["valid"]
            reason = {k: events[1][k] for k in ("resource", "required", "limit")}
            assert reason == blocked["arms"][arm]
            assert reason["required"] > reason["limit"] == env["board"]["optin_shared_bytes"]
            row.update(unavailable=1, arm=arm, **reason)
        yield row


def grouped(raw, dest):
    rows = [r for study in ("chain", "predecessor") for source in ("aten", "lanes", "lm")
            for run in range(3) for r in grouped_trial(raw, Path(study) / f"{source}-{run}.jsonl.gz")]
    assert len(rows) == 2 * 3 * 391
    write(dest / "grouped_alignment.csv", rows)


def compare(raw, dest, partial=False):
    rows = []
    devices = defaultdict(set)
    identities = {(q["frame"], q["identifier"]): q["url"] for q in read(PREVIOUS / "workload_index.csv")}
    for frame, arm in ARMS.items():
        for p in sorted((raw / arm).glob("*.jsonl.gz")):
            row = check_file(raw, p.relative_to(raw))
            rows.append(row)
            key = p.name.rsplit("-", 1)[0]
            url = identities[frame, key] if frame != "J" else "onnxruntime"
            devices[url].add(row["uuid"])
    assert rows and all(len(group) == 1 for group in devices.values())
    if not partial:
        assert set(ARMS.values()) == {Path(r["path"]).parent.name for r in rows}
    write(dest / "primary_alignment.csv", rows)
    counts = {col: sum(t[col] for t in rows) for col in ("shared", "same_order", "different_order", "a100_only", "ada_only",
                                                        "fixed_case", "hashes", "equal_hashes")}
    print("Primary alignment", len(rows), "files", counts)
    changes = [t["path"] for t in rows if t["same_row_order"] == 0 or
               (t["different_order"] and not t["scan_path_changes"])]
    if changes:
        print("Inspect schedule differences", changes)
    if not partial:
        assert not changes, "Resolve schedule drift before interpreting results"
    return rows


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--raw", type=Path, default=HERE / "results/merge")
    cli.add_argument("--out", type=Path, default=HERE / "results/tables")
    opt = cli.parse_args()
    if not __debug__ or opt.out.resolve().is_relative_to(BASE.resolve()):
        cli.error("Enable assertions and use a separate output directory")
    compare(opt.raw, opt.out)
