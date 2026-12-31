"""Archive completed ancillary artifacts. The live GPU worktree stays independent."""
from argparse import ArgumentParser
import csv
import gzip
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil

from experiments.merge.build import RESULTS, NATIVE
from experiments.merge.prepare import ROOT, BUILDS
from comparison import cross, framework, frontier, probes, radix, released, workloads
from progress import REPO, RUN, atomic, write

BASE = REPO / "experiments/results/NVIDIA_H100_PCIe"


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def publish(folder, names, manifest="SHA256SUMS"):
    """Never replace an archived recording. Use a new name for a new attempt."""
    records = []
    for path, rel in sorted(names, key=lambda pair: str(pair[1])):
        dst = folder / rel
        src = digest(path)
        dst.parent.mkdir(exist_ok=True, parents=True)
        if not dst.is_file():
            tmp = dst.with_name(f".{dst.name}.{os.getpid()}")
            try:
                shutil.copyfile(path, tmp)
                if digest(tmp) != src:
                    raise ValueError(f"Source still changing: {path}")
                os.link(tmp, dst)
            finally:
                tmp.unlink(missing_ok=True)
        if digest(dst) != src:
            raise ValueError(f"Archived artifact has changed: {dst}")
        records.append(f"{src}  {rel}\n")
    if not records:
        raise ValueError(f"Nothing to archive in {folder}")
    atomic(folder / manifest, "".join(records))
    print(len(records), "files checked in", folder / manifest)


def builds():
    with (RESULTS / "builds.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert sorted(int(r["id"]) for r in rows) == sorted(NATIVE)
    assert all(r["status"] == "ok" for r in rows)
    logs = RUN / "logs"
    stages = []
    for file in sorted(logs.glob("build-*.log")):
        for line in file.read_text().splitlines():
            if line.startswith("BEGIN "):
                _, module, log = line.split()
            if line.startswith("END "):
                _, name, code, seconds = line.split()
                assert name == module
                stages.append(dict(module=name, code=int(code), wall_s=seconds,
                                   log=log, log_sha256=digest(logs / "build" / log)))
    stages.sort(key=lambda r: (r["module"], r["log"]))
    assert {r["module"] for r in stages if not r["code"]} == set(BUILDS[1:]) | {"mapping_build"}
    audit = RUN / "audit/build_stages.csv"
    write(audit, stages)
    files = [(audit, Path("audit/build_stages.csv"))]
    for path in RESULTS.iterdir():
        if path.is_file() and path.suffix in (".csv", ".jsonl"):
            files.append((path, Path("results") / path.name))
    for name in ("mapping_rebuild", "rebuild", "rebuild_counts", "rebuild_all", "rebuild_families",
                 "rebuild_radix_control"):
        path = RESULTS / "tables" / (name + ".csv")
        if path.is_file():
            files.append((path, Path("results/tables") / path.name))
    publish(BASE / "merge", files, "BUILD_SHA256SUMS")


def preflight():
    """Copy untimed inputs needed by offline readers, outside the timing inventory."""
    attempts = RESULTS.parent / "attempts"
    files = []
    for p in attempts.rglob("*.jsonl.gz"):
        try:
            with gzip.open(p, "rt") as stream:
                rows = [json.loads(line) for line in stream]
        except (EOFError, gzip.BadGzipFile, json.JSONDecodeError):
            continue
        if not rows or rows[-1]["kind"] != "done":
            continue
        assert rows[0]["kind"] == "env" and rows[0]["gpu"] == "NVIDIA H100 PCIe", p
        files.append((p, Path("attempts") / p.relative_to(attempts)))
    if files:
        publish(BASE / "merge", files, "PREFLIGHT_SHA256SUMS")


def release_tables():
    root = RUN / "audit/released"
    write(root / "compare.csv", released(root))
    publish(BASE / "merge/released", [(p, p.name) for p in root.glob("*.csv")])


def cross_tables():
    path = RUN / "audit/cross.csv"
    write(path, cross(BASE / "merge/results/tables"))
    publish(BASE / "merge", [(path, "audit/cross.csv")], "CROSS_SHA256SUMS")


def frontier_tables():
    path = RUN / "audit/frontier.csv"
    inputs = RUN / "audit/workloads.csv"
    write(path, frontier(BASE / "merge/results/tables"))
    write(inputs, workloads(BASE / "merge/results"))
    publish(BASE / "merge", [(path, "audit/frontier.csv"), (inputs, "audit/workloads.csv")],
            "FRONTIER_SHA256SUMS")


def framework_tables():
    path = RUN / "audit/framework.csv"
    write(path, framework(BASE / "merge/results/tables"))
    publish(BASE / "merge", [(path, "audit/framework.csv")], "FRAMEWORK_SHA256SUMS")


def radix_tables():
    path = RUN / "audit/radix.csv"
    write(path, radix(BASE / "merge/results/tables"))
    publish(BASE / "merge", [(path, "audit/radix.csv")], "RADIX_SHA256SUMS")


def residency():
    from residency_check import check
    rows, files = check(RESULTS.parent, RUN, digest)
    path = RUN / "audit/residency_preflight.csv"
    write(path, rows)
    publish(BASE / "merge", [*files, (path, "audit/residency_preflight.csv")], "RESIDENCY_SHA256SUMS")


def probe_tables():
    from experiments.merge.preflight import report
    root = RUN / "audit/probes"
    root.mkdir(exist_ok=True, parents=True)
    # Read only the snapshot and compare against the measuring program's output.
    report(root=BASE / "merge/results", dest=root)
    for name in ("preflight.csv", "preflight_counts.csv"):
        assert digest(root / name) == digest(RESULTS / "tables" / name), name
    write(root / "compare.csv", probes(root))
    publish(BASE / "merge/probes", [(p, p.name) for p in root.glob("*.csv")])


def history_tables():
    from history import compare
    root = RUN / "audit/history"
    root.mkdir(exist_ok=True, parents=True)
    inputs, records = compare(BASE / "merge/probes", BASE / "merge/results")
    write(root / "inputs.csv", inputs)
    write(root / "runs.csv", records)
    publish(BASE / "merge/history", [(p, p.name) for p in root.glob("*.csv")])


def finished(study):
    journal = RUN / "state/events.jsonl"
    if not journal.is_file():
        return []
    events = [json.loads(line) for line in journal.read_text().splitlines(keepends=True) if line.endswith("\n")]
    return [e for e in events if e["job"].startswith(study+"-") and "log" in e
            and e["phase"] in ("end", "error", "skipped")]


def clock_logs(study):
    # An audit snapshot can be requested while the next task is still writing.
    files = []
    for event in finished(study):
        p = RUN / "logs" / study / "clocks" / Path(event["log"]).with_suffix(".csv")
        if p.exists():
            files.append((p, Path("clocks") / p.name))
    return files


def legacy():
    root = RUN / "legacy"
    ex = root / "experiments/results/NVIDIA_H100_PCIe"
    complete = {e["job"].removeprefix("legacy-") for e in finished("legacy") if e["phase"] != "skipped"}
    files = []
    for p in ex.glob("*.csv"):
        key = p.stem + ("_smoke" if p.stem in ("conv_filters", "conv_mitigation") else "")
        if key in complete:
            files.append((p, Path("experiments") / p.name))
    for p in (root / "ViperBench/results").iterdir():
        if p.name.startswith(("elib.H100-PCIe", "profile.H100-PCIe")) or p.suffix == ".json":
            task = {"tuning_cache.json": "sweep", "profile.H100-PCIe.csv": "tilelang",
                    "profile.H100-PCIe.tuned.csv": "tuned", "elib.H100-PCIe.csv": "elib"}.get(p.name, "correctness")
            if task not in complete:
                continue
            if p.name == "tuning_cache.json":
                # Keep only locally tuned keys in the published cache.
                cache = json.loads(p.read_text())
                subset = {k: v for k, v in cache.items() if k.endswith("/H100_PCIe")}
                if not subset:
                    continue
                p = RUN / "audit/tuning_cache.json"
                atomic(p, json.dumps(subset, indent=2) + "\n")
            files.append((p, Path("ViperBench") / p.name))
    extra = RUN / "viper-triton"
    for p in (extra / "results").glob("*.json"):
        if p.name != "tuning_cache.json" and "triton_correctness" in complete:
            files.append((p, Path("ViperBench") / p.name))
    if (extra / "SOURCE_SHA256SUMS").is_file():
        files.append((extra / "SOURCE_SHA256SUMS", "audit/triton_fixtures.sha256"))
    for event in finished("legacy"):
        if event["phase"] != "end":
            p = RUN / "logs/legacy" / event["log"]
            files.append((p, Path("attempts") / p.name))
    if (RUN / "state/skip-legacy").is_file():
        files.append((RUN / "state/skip-legacy", "audit/legacy-stop.txt"))
    publish(BASE / "legacy", files + clock_logs("legacy"))


def pilot():
    import importlib.metadata as packages
    root = RUN / "early/experiments/pilot/results"
    files = []
    for p in root.rglob("*"):
        if not p.is_file() or p.name == "published_h100.csv":
            continue
        if p.name.endswith(".jsonl.gz"):
            with gzip.open(p, "rt") as f:
                rows = [json.loads(line) for line in f]
            if not rows or rows[-1]["kind"] != "done":
                print("Incomplete pilot recording", p)
                continue
            assert rows[0]["gpu"] == "NVIDIA H100 PCIe"
        if p.suffix in {".csv", ".json", ".gz", ".pdf", ".svg", ".png", ".txt"}:
            files.append((p, p.relative_to(root)))
    # The second TileLang and vision stacks are separate PYTHONPATH overlays.
    for name, path in (("environment", RUN / "env/lib/python3.12/site-packages"),
                       ("environment_new", RUN / "pilot-alt"),
                       ("environment_vision", RUN / "assets/vision/deps")):
        versions = sorted((d.name, d.version) for d in packages.distributions(path=[str(path)]))
        assert versions and len({k.lower() for k, _ in versions}) == len(versions), path
        output = RUN / "audit" / (name + ".txt")
        atomic(output, "".join(f"{key}=={version}\n" for key, version in versions))
        files.append((output, output.name))
    publish(BASE / "pilot", files + clock_logs("pilot"))


def runtime_attempt():
    """Keep the stalled JIT launch separate from all completed pilot recordings."""
    import zlib
    src, = (RUN / "quarantine").glob("pilot-runtime-old0-*")
    status = json.loads((src / "status.json").read_text())
    assert status["phase"] == "error" and status["job"] == "pilot-runtime-old0"
    binary, = src.glob("*.so")
    assert digest(binary) == status["loaded_so"]
    partial, = src.glob("*.jsonl.gz.partial")
    stream = zlib.decompressobj(31)
    records = [json.loads(line) for line in stream.decompress(partial.read_bytes()).splitlines()]
    assert not stream.eof and not any(r["kind"] == "done" for r in records)
    env = records[0]
    assert env["gpu"] == "NVIDIA H100 PCIe" and env["packages"]["tilelang"] == "0.1.6.post1"
    assert env["digest"]["runtime.py"] == digest(src / "runtime.py")
    assert [r.get("arm") for r in records if r.get("op") == "conv2d" and
            r["kind"] == "check"] == ["reference", "before"]
    assert not any(r["kind"] == "time" and r["op"] == "conv2d" for r in records)
    assert digest(src / "lower-old.cu") == digest(src / "kernel.cu")
    old = (src / "kernel.cu").read_text()
    assert all(k in old for k in ("__launch_bounds__(512, 1)", "if (256 <= ((int)threadIdx.x))",
                                  "warpgroup_reg_alloc<240>", "warpgroup_reg_dealloc<24>"))
    assert "__launch_bounds__(256, 1)" in (src / "lower-new.cu").read_text()
    assert "REG:128 " in (src / "resources.txt").read_text()
    asm = (src / "sass.txt").read_text()
    assert "USETMAXREG.TRY_ALLOC.CTAPOOL UP0, 0xf0" in asm and "@!P0 BRA 0x210" in asm
    assert "USETMAXREG.DEALLOC.CTAPOOL 0x18" in asm
    files = [partial, binary.with_suffix(".cu"), src / status["log"], src / "kernel.cu",
             src / "runtime.py", src / "status.json", src / "resources.txt", src / "sass.txt",
             src / "lower-new.cu", src / "lower-old.cu"]
    publish(BASE / "pilot/attempts/runtime-old0", [(p, p.name) for p in files])


def packing_failure():
    """Keep both failed NF4 initializations separate from completed trials."""
    from experiments.merge.bnb_build import REVISIONS
    from tempfile import TemporaryDirectory

    name = "1949-smol17-0.jsonl.gz"
    attempts = [json.loads(line) for line in (RESULTS / "attempts.jsonl").read_text().splitlines()]
    failures = [t for t in attempts if t["study"] == "bnb_scope" and t["name"] == "1949-smol17"
                and t["run"] == 0 and t["exit"] == 1][:2]
    assert len(failures) == 2 and all(not t["smoke"] for t in failures)
    dirs = sorted((RUN / "quarantine").glob("bnb_scope-1949-smol17-0-*"))
    first, *later = dirs
    second = later[0] if later else RESULTS / "bnb_scope"
    raw = (first / name, second / name)
    logs = (first / "packing-failure.log", first / "retry.log")
    with TemporaryDirectory(prefix="h100-packing-") as tmp:
        files = []
        configs = []
        for i, (source, log, entry) in enumerate(zip(raw, logs, failures, strict=True), 1):
            with gzip.open(source) as f:
                env, cfg = map(json.loads, f)
            assert env["kind"] == "env" and env["seed"] == 903157 and env["gpu"] == "NVIDIA H100 PCIe"
            assert [env["hw"][k] for k in ("sm", "mem", "other")] == [825, 1593, 0]
            assert env["digest"]["bnb_scope.py"] == digest(REPO / "experiments/merge/bnb_scope.py")
            assert [cfg[k] for k in ("kind", "pr", "model", "run", "smoke")] == [
                "configuration", 1949, "smol17", 0, False]
            assert tuple(cfg["libraries"][k]["git"] for k in ("old", "new")) == REVISIONS[1949]
            configs.append({k: v for k, v in cfg.items() if k != "s"})
            text = log.read_text()
            assert entry["start"] in text
            assert "AssertionError: ('model.layers.0.self_attn.v_proj', torch.Size([16]), torch.Size([16]))" in text
            files.extend([(source, f"attempt-{i}/{name}"), (log, f"attempt-{i}/worker.log")])
        assert configs[0] == configs[1]
        summary = Path(tmp) / "failures.json"
        summary.write_text(json.dumps(failures, indent=2) + "\n")
        publish(BASE / "merge/attempts/bnb_packing", [*files, (summary, summary.name)])


def packing_dependencies():
    """Preserve the dependency checks for the two untimed confirmation processes."""
    from tempfile import TemporaryDirectory

    journal = (RUN / "state/events.jsonl").read_text().splitlines()
    event, = [r for r in map(json.loads, journal) if r["job"] == "0933-extras-extras"
              and r["phase"] == "begin" and "--only" not in r["command"]]
    log = (RUN / "logs/measure" / event["log"]).read_text()
    attempts = [json.loads(s) for s in (RESULTS / "attempts.jsonl").read_text().splitlines(keepends=True)
                if s.endswith("\n")]
    with TemporaryDirectory(prefix="h100-dependent-") as tmp:
        files = []
        for r in (1, 2):
            row, = [v for v in attempts if v["study"] == "bnb_scope" and v["name"] == "1949-smol17"
                    and v["run"] == r and v.get("exit") == 1]
            prefix = f"{{'study': 'bnb_scope', 'name': '1949-smol17', 'run': {r},"
            start = log.index("BEGIN " + prefix)
            end = log.index("\n", log.index("END " + prefix, start))
            text = log[start:end] + "\n"
            assert row["start"] in text and "AssertionError:" in text and "1949-smol17-0.jsonl.gz" in text
            assert 'records[-1]["kind"] == "done"' in text and "begin 1949-smol17 " not in text
            path = Path(tmp) / f"dependent-run-{r}.log"
            path.write_text(text)
            files.append((path, path.name))
        publish(BASE / "merge/attempts/bnb_packing", files, "DEPENDENCIES_SHA256SUMS")


def bnb_subset():
    """Preserve the earlier 45-setting report before publishing the recovered 54 settings."""
    from progress import snapshot_lock

    base = BASE / "merge"
    folder = base / "attempts/bnb_subset"
    original = base / "TABLES-reductions-split-bnb.sha256"
    saved = folder / "SHA256SUMS"
    with snapshot_lock(write=True):
        if saved.exists():
            assert not original.exists()
            for line in saved.read_text().splitlines():
                value, name = line.split("  ", 1)
                assert digest(folder / name) == value
            print("Earlier NF4 report already saved", folder)
            return
        for r in range(3):
            with gzip.open(base / f"results/bnb_scope/1949-smol17-{r}.jsonl.gz") as raw:
                rows = list(map(json.loads, raw))
            assert rows[-1]["kind"] == "done" and rows[1]["run"] == r
            assert rows[2]["kind"] == "packing_stream" and rows[2]["stream"] == "default"
            assert rows[3]["kind"] == "packed" and rows[3]["equal"] and rows[3]["n"] == 168
            assert sum(t["kind"] == "complete" for t in rows) == 9
        with (base / "results/tables/bnb/nf4_path.csv").open() as f:
            prior = list(csv.DictReader(f))
        assert len(prior) == 45 and all(t["model"] != "smol17" for t in prior)
        lines = original.read_text().splitlines(keepends=True)
        retained = []
        names = set()
        for line in lines:
            value, name = line.rstrip().split("  ", 1)
            assert Path(name).parts[:2] == ("results", "tables") and ".." not in Path(name).parts
            assert digest(base / name) == value
            if name.startswith("results/tables/bnb/"):
                names.add(base / name)
            else:
                retained.append(line)
        tables = base / "results/tables/bnb"
        assert len(lines) == 29 and len(retained) == 15 and len(names) == 14
        assert names == set(tables.iterdir())
        assert not folder.exists() and not (base / "TABLES-reductions-split.sha256").exists()
        (folder / "results/tables").mkdir(parents=True)
        for line in retained:
            value, name = line.rstrip().split("  ", 1)
            shutil.copyfile(base / name, folder / name)
            assert digest(folder / name) == value
        atomic(base / "TABLES-reductions-split.sha256", "".join(retained))
        tables.rename(folder / "results/tables/bnb")
        original.rename(saved)
        print("Preserved the partial NF4 report with its original 29 checksums", saved)


def packing_recovery():
    """Archive the one restricted extras invocation between neighbors and author."""
    base = BASE / "merge"
    events = list(map(json.loads, (base / "audit/through_coat.jsonl").read_text().splitlines()))
    starts = [i for i, e in enumerate(events) if e["job"] == "0933-extras-extras" and e["phase"] == "begin"]
    first, second = starts
    assert events[first+1]["phase"] == "error"
    assert events[second-1]["job"] == "0935-neighbors-neighbors_suite" and events[second-1]["phase"] == "end"
    assert events[second]["command"] == events[first]["command"] + ["--only", "1949-smol17"]
    assert events[second+1]["phase"] == "end" and events[second+1]["log"] == events[second]["log"]
    source = RUN / "logs/measure" / events[second]["log"]
    lines = source.read_text().splitlines()
    assert sum(s.startswith("BEGIN ") for s in lines) == sum(s.startswith("END ") for s in lines) == 3
    assert sum(s.startswith("complete 1949-smol17 ") for s in lines) == 27
    assert all("1949-smol17" in s for s in lines if s.startswith(("BEGIN ", "END ")))
    assert not any("Traceback" in s for s in lines)
    publish(base / "attempts/bnb_packing", [(source, "recovery.log")], "RECOVERY_SHA256SUMS")


def closing_logs():
    """Preserve the queue exit separately from the three final command outcomes."""
    from cutoff import LAST

    base = BASE / "merge"
    events = list(map(json.loads, (base / "audit/through_coat.jsonl").read_text().splitlines()))
    assert events[-1] == json.loads((RUN / "state/events.jsonl").read_text().splitlines()[-1])
    assert events[-1]["job"] == LAST
    files = []
    for event, count in zip(events[-5::2], (408, 5, 15), strict=True):
        assert event["phase"] == "end"
        source = RUN / "logs/measure" / event["log"]
        lines = source.read_text().splitlines()
        assert sum(t.startswith("BEGIN ") for t in lines) == sum(t.startswith("END ") for t in lines) == count
        assert not any(t.startswith(("ERROR ", "Traceback ")) for t in lines)
        files.append((source, source.name))
    queue, = (p for p in (RUN / "logs").glob("queue-*.log") if events[-1]["log"] in p.read_text())
    assert " exit " in queue.read_text().splitlines()[-1]
    publish(base / "audit/queue", [*files, (queue, "queue.log")])


def unet_preflight():
    """Audit the allocation-only retry of the U-Net graph capture on the smoke inputs."""
    from experiments.merge.gn_prefix_check import parse
    from experiments.merge.stats import data, flatten_hw
    original, = (BASE / "merge/attempts").glob("gn_prefix_h100_*")
    partial = original / "unet-0.jsonl.gz.partial"
    with gzip.open(partial, "rt") as stream:
        before = [json.loads(line) for line in stream]
    assert before[0]["gpu"] == "NVIDIA H100 PCIe" and before[1]["smoke"] is False
    assert before[-1]["kind"] == "setup" and not any(r["kind"] == "time" for r in before)
    folder, = (RUN / "quarantine").glob("gn_prefix_smoke_expand_*")
    path = folder / "unet-0.jsonl.gz"
    rows = data(path)
    assert rows[0]["gpu"] == "NVIDIA H100 PCIe" and rows[0]["digest"] == before[0]["digest"]
    assert rows[1]["smoke"] is True and rows[-1]["kind"] == "done"
    assert all((hw["sm"], hw["mem"], hw["other"]) == (825, 1593, 0) for hw in flatten_hw(rows))
    times, _, graphs, checks, problems, inputs = parse(folder, "unet", 0, True)
    assert (len(times), len(graphs), len(checks), len(inputs)) == (4, 130, 152, 2)
    assert not problems and all(t["valid"] for t in checks)
    def setups(records):
        return [r for r in records if r["kind"] == "setup" and r["batch"] == 16]
    previous, current = setups(before), setups(rows)
    assert len(previous) == 57 and len(current) == 65
    comparisons = []
    for pos, (old, new) in enumerate(zip(previous, current[:57], strict=True)):
        assert all(old[k] == new[k] for k in ("arm", "gn", "target", "size", "panel"))
        comparisons.append(dict(position=pos, arm=old["arm"], gn_nodes=old["gn"], same_gn=1,
                                old_total=old["total"], smoke_total=new["total"],
                                old_other=old["other"], smoke_other=new["other"],
                                same_other=int(old["other"] == new["other"])))
    output = folder / "comparison.csv"
    write(output, comparisons)
    ev, = [r for r in finished("preflight") if r["job"] == "preflight-gn_prefix-unet-expand"]
    assert ev["phase"] == "end"
    info = folder / "preflight.json"
    atomic(info, json.dumps(dict(event=ev, PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True",
                                 inputs=len(inputs), checks=len(checks), captures=len(graphs),
                                 changed_other=[r["arm"] for r in comparisons if not r["same_other"]],
                                 original_file_sha=digest(partial)), indent=2) + "\n")
    files = [path, output, info, RUN / "logs/measure" / ev["log"]]
    publish(BASE / "merge/attempts" / folder.name, [(p, p.name) for p in files])


def gn_prefix():
    from comparison import gn_prefix as paired
    events = list(map(json.loads, (RUN / "state/events.jsonl").read_text().splitlines()))
    completed = {t["log"] for t in events if t["phase"] == "end" and "-gn_prefix-" in t["job"]}
    runs = [t for t in events if t["phase"] == "begin" and t.get("log") in completed
            and t["job"][0].isdigit() and "-gn_prefix-" in t["job"]]
    assert len(runs) == 9
    for t in runs:
        config = "expandable_segments:True" if "unet" in t["command"] else None
        assert t.get("PYTORCH_CUDA_ALLOC_CONF") == config
    folder = BASE / "merge"
    file = RUN / "audit/gn_prefix.csv"
    write(file, list(paired(folder / "results/tables")))
    info = RUN / "audit/gn_prefix_commands.json"
    atomic(info, json.dumps(runs, indent=2) + "\n")
    publish(folder, [(p, Path("audit") / p.name) for p in (file, info)], "GN_PREFIX_SHA256SUMS")


if __name__ == "__main__":
    if ROOT != RUN / "source" or ROOT == REPO or not __debug__:
        raise SystemExit("Use the isolated H100 environment")
    options = dict(builds=builds, preflight=preflight, released=release_tables, probes=probe_tables,
                   history=history_tables, cross=cross_tables, frontier=frontier_tables,
                   framework=framework_tables, radix=radix_tables, residency=residency, legacy=legacy, pilot=pilot,
                   runtime_attempt=runtime_attempt, unet_preflight=unet_preflight, gn_prefix=gn_prefix,
                   packing_failure=packing_failure, packing_dependencies=packing_dependencies,
                   bnb_subset=bnb_subset, packing_recovery=packing_recovery, closing_logs=closing_logs)
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=list(options))
    options[parser.parse_args().stage]()
