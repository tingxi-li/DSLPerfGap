"""Freeze K2f from process-zero observations before the final K2c process."""
from argparse import ArgumentParser
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from experiments.merge import address_transfer as study
from experiments.merge.design import read
from experiments.merge.stats import write_csv
from archive import BASE, REPO, ROOT, RUN, digest, publish
from progress import snapshot_lock


def before_confirmation(folder, utc):
    jobs = [t for t in read(folder / "audit/commands.csv") if t["job"].endswith("-family-family")]
    assert len(jobs) == 63
    assert all(t["phase"] == "end" and datetime.fromisoformat(t["utc"]) <= utc for t in jobs[:21])
    for t in jobs[42:]:
        if t["log"]:
            # run.py embeds the wall-clock start in ns in each command's log name.
            assert utc.timestamp() < int(t["log"].split(".")[-2]) / 1e9, t["job"]


def generate(folder, temp):
    """Expose only the first processes and the two source tables to the forecaster."""
    raw = folder / "results"
    models = {"flat": [t["model"] for t in read(study.HERE / "flat_models.csv")],
              "family": list(study.selected())}
    assert [len(set(z)) for z in models.values()] == [6, 21]
    data = temp / "inputs"
    tables = data / "tables"
    tables.mkdir(parents=True)
    hashes = {}
    inventory = {(v["arm"], v["job"]): v for v in read(folder / "audit/inventory.csv")}
    for arm, names in models.items():
        (data / arm).mkdir()
        for model in names:
            job = model + "-0"
            row = inventory[arm, job]
            path = Path(arm) / (job + ".jsonl.gz")
            assert row["gpu"] == "NVIDIA H100 PCIe" and not row["review"]
            shutil.copyfile(raw / path, data / path)
            hashes[str(path)] = digest(data / path)
            assert hashes[str(path)] == row["file_sha"]
    expected = {line.split("  ", 1)[1]: line[:64] for p in folder.glob("TABLES-*.sha256")
                for line in p.read_text().splitlines()}
    for name in ("flat_signatures.csv", "flat_local_runs.csv"):
        shutil.copyfile(raw / "tables" / name, tables / name)
        hashes["tables/" + name] = digest(tables / name)
        assert hashes["tables/" + name] == expected["results/tables/" + name]
    target = temp / "address_predictions_frozen.csv"
    rows = study.predictions(data, tables)["predictions"]
    assert len(rows) == 42 * len(study.PHASE) * len(study.CLASSIFY)
    write_csv(target, rows)
    prior = study.HERE / "address_predictions_frozen.csv"
    assert digest(prior) == "df1e1805da20a24a530c55c53b2063f04401692e3dd36fe17695f1db2b0be5b4"
    for a, h in zip(read(prior), read(target), strict=True):
        assert a.keys() == h.keys()
        assert all(a[k] == h[k] for k in a if k not in
                   ("old0", "predicted_us", "predicted", "warn1", "warn2", "warn5"))
    return target, dict(inputs=hashes, predictions=digest(target), rows=len(rows),
                        source=digest(study.HERE / "address_transfer.py"), prior=digest(prior))


def verify(folder, rebuilt=None):
    archive = folder / "forecasts"
    meta = json.loads((archive / "address.json").read_text())
    before_confirmation(folder, datetime.fromisoformat(meta.pop("utc")))
    with TemporaryDirectory(prefix="h100-address-") as tmp:
        target, computed = generate(folder, Path(tmp))
        assert meta == computed and digest(archive / target.name) == computed["predictions"]
        if rebuilt is not None:
            assert digest(rebuilt / "address_predictions.csv") == computed["predictions"]
    print("Verified", computed["rows"], "K2f predictions from the local first processes", flush=True)


def main():
    if not __debug__ or ROOT != RUN / "source" or ROOT == REPO or os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise SystemExit("Use the CPU-only H100 copy environment")
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--freeze", action="store_true")
    args = parser.parse_args()
    folder = BASE / "merge"
    archive = folder / "forecasts"
    if args.freeze:
        with TemporaryDirectory(prefix="h100-address-") as tmp, snapshot_lock(write=True):
            target, record = generate(folder, Path(tmp))
            if archive.exists():
                raise SystemExit("This forecast already exists. Omit --freeze to verify it.")
            utc = datetime.now(timezone.utc)
            before_confirmation(folder, utc)
            events = [json.loads(s) for s in (RUN / "state/events.jsonl").read_text().splitlines()]
            assert not any(t["job"].endswith("-family-family") and t["phase"] == "begin"
                           and t["command"][-1] == "2" for t in events)
            log = Path(tmp) / "address.json"
            log.write_text(json.dumps(dict(utc=utc.isoformat(), **record), indent=2, sort_keys=True) + "\n")
            publish(archive, [(target, target.name), (log, log.name)])
            print("Frozen", utc.isoformat(), record["predictions"], flush=True)
    with snapshot_lock():
        verify(folder)


if __name__ == "__main__":
    main()
