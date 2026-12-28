"""Document superseded measurements and input development outside all estimators."""
import gzip
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZIP_STORED, ZipFile, ZipInfo

from . import audit
from .alignment import cases
from .primary import BASE, contents, write

NAME = "lm-before-order-reservation"
PRS = ("3356", "3465", "3510", "4153")
PILOT = "fixture-before-native"


def preserve_fixtures(private, out):
    """Preserve the entire prototype batch, even the files that passed."""
    from .archive import sync
    folder = private / "attempts" / PILOT
    target = out / "history" / PILOT
    if not folder.is_dir():
        return
    for p in sorted(folder.rglob("*")):
        rel = p.relative_to(folder)
        if p.is_file() and rel.parts[0] not in ("by-device", "monitors"):
            sync(p, target / rel)
    dest = target / "monitors.zip"
    with ZipFile(dest.with_suffix(".tmp"), "w", compression=ZIP_STORED) as z:
        for p in sorted((folder / "monitors").rglob("*")):
            if p.is_file():
                z.writestr(ZipInfo(str(p.relative_to(folder))), p.read_bytes())
    dest.with_suffix(".tmp").replace(dest)


def verify_fixtures(root, out):
    folder = root / "history" / PILOT
    if not folder.exists():
        return
    rows, seen = [], set()
    with ZipFile(folder / "monitors.zip") as old, ZipFile(root / "monitors.zip") as final:
        assert not set(old.namelist()).intersection(final.namelist())
        for path in sorted(folder.glob("*/*/*.jsonl.gz")):
            smoke = path.parent.parent.name == "attempts"
            target = root / ("attempts" if smoke else "merge") / path.parent.name / path.name
            with gzip.open(path, "rt") as f:
                env, *body, last = map(json.loads, f)
            new = audit.first(target)
            for name in ("fixture.py", "fixture.cu"):
                assert env["digest"][name] == sha256((folder / (name + ".txt")).read_bytes()).hexdigest()
            assert "fixture.cu" not in new["digest"] and new["digest"]["fixture.py"] != env["digest"]["fixture.py"]
            assert env["board"]["uuid"] == new["board"]["uuid"] and env["seed"] == new["seed"]
            tag = env["board"]["monitor"]
            seen.update((tag, audit.meta(tag)))
            receipt = json.loads(old.read(audit.meta(tag)))
            replacement = json.loads(final.read(audit.meta(new["board"]["monitor"])))
            assert replacement["start"] > receipt["end"] and receipt["monitor"] == tag
            completed = last["kind"] == "done"
            assert receipt["status"] == int(not completed)
            if not completed:
                assert "AssertionError:" in path.with_suffix(".txt").read_text()
                if smoke:
                    assert last["kind"] == "input" and not last["matches"]
            rows.append(dict(path=str(path.relative_to(folder)), gpu=env["board"]["index"],
                             stage="preflight" if smoke else "timing", complete=int(completed),
                             reason="batch_superseded" if completed else "input_mismatch",
                             sha256=sha256(path.read_bytes()).hexdigest(), monitor=tag,
                             replacement=new["board"]["monitor"]))
        assert len(rows) == 24 and len(seen) == 48 and seen == set(old.namelist())
    assert sum(r["complete"] for r in rows) == 18
    write(out / "fixture_history.csv", rows)


def preserve(private, out):
    """Only the initial port had the order-reservation issue. Fresh replications start corrected."""
    from .archive import sync
    preserve_fixtures(private, out)
    old = private / "attempts" / NAME
    if not old.is_dir():
        return
    target = out / "history" / NAME
    for pr in PRS:
        name = pr + "-0.jsonl.gz"
        src = old / "source/experiments/merge/results/lm" / name
        sync(src, target / name)
    sync(old / "lm.py", target / "lm.py.txt")
    dest = target / "monitors.zip"
    with ZipFile(dest.with_suffix(".tmp"), "w", compression=ZIP_STORED) as z:
        for p in sorted(target.glob("*.jsonl.gz")):
            tag = audit.first(p)["board"]["monitor"]
            for path in (tag, audit.meta(tag)):
                z.writestr(ZipInfo(path), (private / path).read_bytes())
    dest.with_suffix(".tmp").replace(dest)


def orders(path):
    _, events = contents(path)
    return {(key, phase): row["order"] for key, phases in cases(events).items() for phase, row in phases.items()}


def verify(root, out):
    verify_fixtures(root, out)
    target = root / "history" / NAME
    if not target.exists():
        return
    old_code = sha256((target / "lm.py.txt").read_bytes()).hexdigest()
    assert {f.name for f in target.glob("*.jsonl.gz")} == {pr + "-0.jsonl.gz" for pr in PRS}
    rows = []
    with ZipFile(target / "monitors.zip") as z, ZipFile(root / "monitors.zip") as current:
        assert not set(z.namelist()).intersection(current.namelist())
        assert len(z.namelist()) == 2 * len(PRS)
        for pr in PRS:
            file = pr + "-0.jsonl.gz"
            path = target / file
            new = root / "merge/lm" / file
            a, b = map(audit.first, (path, new))
            assert a["seed"] == b["seed"] and a["board"]["uuid"] == b["board"]["uuid"]
            assert a["digest"]["lm.py"] == old_code != b["digest"]["lm.py"]
            assert dict(a["digest"], **{"lm.py": b["digest"]["lm.py"]}) == b["digest"]
            entry = audit.record(path, target)
            trace = audit.monitor(z, entry["monitor"], [entry])
            base, old, updated = map(orders, (BASE / "lm" / file, path, new))
            assert old.keys() == updated.keys() <= base.keys()
            assert all(base[k] == v for k, v in updated.items())
            count = sum(base[k] != v for k, v in old.items())
            rows.append(dict(pr=pr, run=0, gpu=trace["gpu"], uuid=trace["uuid"], status="superseded",
                             file=file, sha256=entry["sha256"], monitor=entry["monitor"],
                             compared=len(old), mismatched_order=count, corrected_order_mismatches=0))
    assert [r["mismatched_order"] for r in rows] == [0, 92, 0, 232]
    write(out / "superseded.csv", rows)
