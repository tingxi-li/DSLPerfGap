"""Recheck the fixed-input K and M sensitivity against both sets of original measurements."""
from argparse import ArgumentParser
from collections import Counter
import gzip
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from .alignment import check_file, digest
from .primary import BASE, HERE, compare, contents, rebuild, write


def files(group, path):
    with gzip.open(path, "rt") as stream:
        env, config = json.loads(next(stream)), json.loads(next(stream))
    assert env["kind"] == "env"
    assert env["board"]["arch"] == "sm_89" and env["board"]["sm_target"] == 675
    for name in ("fixture.py", "driver_graph.py", "residency_driver.py"):
        source = (HERE if name == "fixture.py" else BASE.parent) / name
        assert env["digest"][name] == sha256(source.read_bytes()).hexdigest()
    receipt = config if config["kind"] == "fixture" else config["fixture"]
    assert receipt["group"] == group and receipt["source"] == env["digest"]["fixture.py"]
    assert receipt["method"] == "aten_native_grid" and receipt["torch"] == "2.8.0+cu126"
    assert receipt["block"] == 256 and receipt["max_blocks"] == 864 and receipt["native_blocks"] == 852
    return env, receipt


def hashes(path):
    env, records = contents(path)
    values = {}
    for (_, i), items in records.items():
        case, = (q for q in items if q["kind"] == "case")
        values[int(i)] = digest(case)
    assert set(values) == set(range(len(values))) and all(values.values())
    return env, values


def verify_file(raw, view, group, file, matches):
    stem = file.name.removesuffix(".jsonl.gz")
    pr, trial = (int(t) for t in stem.split("-"))
    relative = Path(group) / file.name
    baseline, old = hashes(BASE / relative)
    native, original = hashes(raw / relative)
    fresh, fixed = hashes(file)
    env, info = files(group, file)
    assert fresh == env and env["seed"] == baseline["seed"] == native["seed"]
    assert fresh["board"]["uuid"] == native["board"]["uuid"]
    assert len({native["board"]["monitor"], fresh["board"]["monitor"]}) == 2
    assert (info["pr"], info["run"]) == (pr, trial)
    assert fixed == old and original.keys() == old.keys()
    for i in old:
        key = ("K" if group == "aten" else "M", str(pr), str(i))
        by_seed = matches.setdefault(key, {})
        assert trial in (0, 1, 2) and trial not in by_seed
        by_seed[trial] = int(original[i] == old[i])
    reference = sha256((json.dumps(old, sort_keys=True) + "\n").encode()).hexdigest()
    assert info["reference"] == reference == env["digest"][f"{group}-inputs-{stem}.json"]
    row = check_file(view, relative)
    assert row["same_row_order"] == 1 and not row["different_order"]
    assert row["equal_hashes"] == len(old) == row["hashes"]
    if trial == 0:
        smoke = raw.parent / f"attempts/{group}_fixed_preflight/{pr}-3.jsonl.gz"
        start, check = files(group, smoke)
        assert check["smoke"] and all(check[k] == v for k, v in info.items())
        assert start["board"]["uuid"] == env["board"]["uuid"]
        with gzip.open(smoke, "rt") as stream:
            begin, head, *cases, end = (json.loads(line) for line in stream)
        assert begin == start and head == check and end["kind"] == "done"
        assert len(cases) == len(old)
        assert all(t["kind"] == "input" and t["matches"] for t in cases)
        assert {t["index"]: t["hashes"] for t in cases} == old
    return dict(group=group, pr=pr, trial=trial, native_matches=sum(original[i] == old[i] for i in old),
                method=info["method"], source=info["source"], **row)


def summarize(old, native, fixed, dest, matches):
    rows, tally = [], Counter()
    for key, baseline in old[1].items():
        if key[0] not in ("K", "M") or baseline["dev"] == "1":
            continue
        a, b = native[1][key], fixed[1][key]
        assert a["uuid"] == b["uuid"]
        row = dict(frame=key[0], pr=key[1], index=key[2])
        for trial in (0, 1, 2):
            row[f"native_matches_a100_{trial}"] = matches[key][trial]
        compare_all = all(item["eligible"] for item in (baseline, a, b))
        row["frozen_common"] = int(compare_all and baseline["admitted"])
        for name, item in (("a100", baseline), ("native", a), ("fixed", b)):
            for field in ("valid", "status", "raw_label", "admitted", "eligible",
                          "ratio1", "lo1", "hi1", "ratio2", "lo2", "hi2", "joint", "joint2"):
                row[f"{name}_{field}"] = item.get(field, "")
        if row["frozen_common"]:
            tally[key[0], baseline["raw_label"], a["raw_label"], b["raw_label"]] += 1
        rows.append(row)
    write(dest / "fixture_inputs.csv", rows)
    write(dest / "fixture_transitions.csv", [
        dict(frame=f, a100=x, native=y, fixed=z, count=n) for (f, x, y, z), n in sorted(tally.items())])


def verify(raw, dest, *, baseline=None, native=None):
    """Substitute only the two explicitly identified groups in an ephemeral read-only view."""
    raw = raw.resolve()
    with TemporaryDirectory() as tmp:
        view = Path(tmp)
        for child in raw.iterdir():
            path = raw / (child.name + "_fixed") if child.name in ("aten", "lm") else child
            (view / child.name).symlink_to(path)
        rows, matches = [], {}
        for group in ("aten", "lm"):
            paths = sorted((raw / f"{group}_fixed").glob("*.jsonl.gz"))
            assert len(paths) == 24 and {p.name for p in paths} == {p.name for p in (BASE / group).glob("*.jsonl.gz")}
            part = [verify_file(raw, view, group, path, matches) for path in paths]
            total = sum(r["hashes"] for r in part)
            assert total == {"aten": 3669, "lm": 2820}[group]
            print(group, sum(r["native_matches"] for r in part), "native matches,", total, "fixed matches")
            rows.extend(part)
        assert len({r["source"] for r in rows}) == 1
        assert len(matches) == 2163 and all(len(v) == 3 for v in matches.values())
        write(dest / "fixture_alignment.csv", rows)
        baseline = baseline or rebuild(BASE, historical=True)
        native = native or rebuild(raw)
        fixed = rebuild(view)
        compare(baseline, fixed, dest / "fixed_inputs")
        summarize(baseline, native, fixed, dest, matches)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=HERE / "results/merge")
    parser.add_argument("--out", type=Path, default=HERE / "results/tables")
    args = parser.parse_args()
    if not __debug__ or args.out.resolve().is_relative_to(BASE.resolve()):
        parser.error("Enable assertions and keep the A100 archive read-only")
    verify(args.raw, args.out)
