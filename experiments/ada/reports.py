"""Recompute the closed study's offline reports on the SM89 archive in a disposable tree.

Every measurement reader runs in a separate process without visible GPUs,
model assets or build caches. Archive the CSV contents, with the larger
tables grouped in zip files. The legacy device writers use a placeholder
"A100" prefix internally, so their output is never published directly.
"""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

from experiments.merge import verify as original
from . import products
from .primary import BASE, HERE, read, write
from .stage import stage

# Direct access for the cross-device serializers, primary ledger and model endpoints.
OPEN = set("""
pairs native_cells evidence replication/pairs replication/evidence
ggml_cells ort_cells aten_cells lanes_cells lm_cells
model_baselines transfer_settings transfer_views later_transfer_cases model_pairs mix_effects mix_decode_effects
mix_crossings mix_decode_crossings
framework_changes framework_inputs neighbors_panels neighbors_inputs neighbors_links light_panels light_inputs
coat_models coat_sites bags_cells segments_cells
greedy_cells change_index workload_index frontier_inventory frontier_counts inventory
protocol_files rebuild_families rebuild_counts mapping_rebuild
backend_unavailable score_fp_paired flash_tiles_draws ada_residency_paired ada_residency_totals
augment_panels published_deployments published_models review_panels fw_published_panels
rq1_profiles rq1_guards rq1_coverage rq2_inventory rq2_edges rq2_controls
match_edges replication/match_edges review_coordinates_pairs rq2_dimensions
mapping_predictions mapping_primary mapping_effects
sparse_transfer_inputs sparse_transfer_pairs bags_pairs
router_discrepancies router_by_path
topk_switch_paths topk_switch_versions
suite_cells suite_dispatch suite_panels
topk_native submit_calls submit_cases
rollout_local rollout_effects rollout_decisions gn_prefix_curves gn_prefix_summary gn_prefix_estimates gn_prefix_inputs
bias_local_cases bias_local_choices bias_full_summary
address_source address_rates address_predictions address_effects address_summary order_review_gates
nms_model_effects nms_model_requests nms_cap_effects nms_offset_counts nms_offset_replays
nms_heap_effects nms_heap_transitions
scaled_rebuild
chain_summary chain_panels chain_checks chain_cells
predecessor_decisions predecessor_panels predecessor_checks predecessor_pairs
fw_lineage_compiled later_lineage_compiled later_lineage_lines later_lineage_operators
""".split())


def environment(work):
    return dict(os.environ, PYTHONPATH=str(work), PYTHONDONTWRITEBYTECODE="1", PYTHONHASHSEED="123",
                ATEN_ARCH="89", ORT_ARCH="89", GGML_ARCH="89", FRAMEWORK_ARCH="89",
                TORCH_CUDA_ARCH_LIST="8.9",
                PYTHONNOUSERSITE="1", MERGE_DATA=str(work / "no_assets"), MERGE_CACHE=str(work / "no_cache"),
                PILOT_DATA=str(work / "no_pilot"), TRANSFER_CACHE=str(work / "no_transfer"),
                CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1", OPENBLAS_NUM_THREADS="1",
                OPENBLAS_CORETYPE="Haswell",
                NPY_DISABLE_CPU_FEATURES="AVX512F,AVX512_SKX,AVX512_CLX,AVX512_CNL,AVX512_ICL")


def populate(root, work):
    stage(work, offline=True)
    dest = work / "experiments/merge"
    for src, name in ((root / "merge", "results"), (root / "attempts", "attempts")):
        for p in src.glob("*/*.jsonl.gz"):
            rel = p.relative_to(src)
            target = dest / name / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(p, target)
        for p in src.glob("*.csv"):
            shutil.copyfile(p, dest / name / p.name)
    shutil.copyfile(root / "merge/flat_catalog.jsonl", dest / "results/flat_catalog.jsonl")
    tables = dest / "results/tables"
    tables.mkdir()
    return tables


def launch(work, args, *, verbose=False):
    proc = subprocess.run([sys.executable, *args], env=environment(work), cwd=work,
                          capture_output=True, text=True)
    if verbose or proc.returncode:
        print(proc.stdout[-3600:], proc.stderr[-2200:], sep="", flush=True)
    proc.check_returncode()


def require_stage():
    if "experiments.ada.guard" not in (BASE.parent / "locked.sh").read_text():
        raise RuntimeError("Write supplementary reports only in the isolated Ada reader tree")


def run_fixed():
    """Run inside the isolated tree. Use the original K/M graph and numeric checks."""
    require_stage()
    from experiments.merge import aten_report, lm_report
    raw = BASE.resolve()
    with TemporaryDirectory() as temp:
        view = Path(temp)
        for group in ("aten", "lm"):
            (view / group).symlink_to(raw / (group + "_fixed"))
        for path in raw.glob("*.csv"):
            (view / path.name).symlink_to(path)
        for module in (aten_report, lm_report):
            module.main(view, raw / "tables/fixed")


def run_scaled(root):
    """Use the staged SM89 reader on the original measurement and the separate rebuild."""
    require_stage()
    from experiments.merge.clean_code import summarize
    from experiments.merge.stats import write_csv
    builds, text = products.scaled_inputs(Path(root))
    rows = list(summarize(builds, text, {"scaled"}))
    assert len(rows) == 4 and all(t["ordered"] and t["bag"] for t in rows)
    write_csv(BASE / "tables/scaled_rebuild.csv", rows)


def members(name):
    if name == "integrity":
        return ["audit --sm 675"]
    if name == "address_transfer":
        # K2f freezes the rule. K2b costs and the K2c old model come from this recording.
        return ["address_transfer --new-recording"]
    return original.STAGES[name]


def rebuild(work, jobs=4, *, verbose=False, selected=None):
    stages = selected or original.snapshot_stages()
    def execute(name):
        if name == "residency":
            print("Recompute SM89 occupancy control", flush=True)
            launch(work, ["-m", "experiments.ada.occupancy_report", "--root", "experiments/merge/results",
                          "--out", "experiments/merge/results/tables"], verbose=verbose)
            return
        for item in members(name):
            print("Recompute", item, flush=True)
            module, *args = item.split()
            launch(work, ["-m", "experiments.merge." + module, *args], verbose=verbose)
    original.dispatch(stages, jobs, execute)
    if not selected:
        launch(work, ["-c", "from experiments.ada.reports import run_fixed; run_fixed()"], verbose=verbose)


def transfer(root, work):
    launch(work, ["-m", "experiments.ada.transfer", "score", "--archive", str(root / "transfer")])
    print("Verified 21 RQ2 tables on each of four GPUs", flush=True)


def independent(work, jobs, *, verbose=False):
    """Use the closeout's second set of readers after the main tables are complete."""
    directory = work / "experiments/merge"
    readers = (directory / "a100_readers.txt").read_text().split()
    assert len(set(readers)) == len(readers) == 25

    def run(name):
        assert name.isidentifier()
        launch(work, ["-I", "-S", str(directory / f"{name}.py")], verbose=verbose)

    with ThreadPoolExecutor(max_workers=jobs) as pool:
        list(pool.map(run, readers))
    print("Verified Ada results with", len(readers), "standalone readers", flush=True)


def scheduling(root, work):
    """Re-derive placement from the historical inventory, without running a GPU job."""
    plans = work / "schedules"
    plans.mkdir()
    launch(work, ["-c", "from pathlib import Path; from experiments.ada.replay import prepare; "
                        "prepare(Path('schedules'))"])
    from .archive import schedule, verify_schedule
    verify_schedule(schedule(plans), root, plans)
    assert (plans / "schedule.csv").read_bytes() == (root / "tables/schedule.csv").read_bytes()


def report_files(folder):
    return {str(p.relative_to(folder)): p for p in sorted(folder.rglob("*.csv"))
            if not p.name.startswith("device_")}


def coverage(root, out, projections):
    """Require an explicit disposition for every A100 analysis, independent of the stage list."""
    from experiments.merge.check_device_keys import SNAPSHOT
    reference = BASE / "tables"
    old = {str(f.relative_to(reference)) for f in reference.rglob("*.csv")}
    files = {t["name"]: t["archive"] for t in read(root / "reports/index.csv")}
    reasons = {f"device_{name}.csv": "paired" for name in SNAPSHOT}
    reasons.update({f"control_{name}.csv": "a100_history" for name in ("preflight", "probe", "files", "mixtures")})
    reasons.update({f"residency_{name}.csv": "infeasible" for name in
                    ("cases", "checks", "edges", "paired", "runs", "totals")})
    if not (root / products.SCALED).is_dir():
        reasons["scaled_rebuild.csv"] = "no_second_build"
    assert old - files.keys() == reasons.keys(), (old - files.keys()) ^ reasons.keys()
    rows = []
    for name in sorted(old | files.keys()):
        if name in old:
            status = reasons.get(name, "recomputed")
        elif name.startswith("ada_residency_"):
            status = "ada_residency"
        elif name.startswith("fixed/"):
            status = "fixed_tensor"
        else:
            status = "additional"
        if status == "paired":
            assert (projections / name).is_file(), name
            path = "tables/" + name
        elif name in files:
            path = "reports/" + (files[name] or name)
        else:
            path = ""
        rows.append(dict(name=name, a100=int(name in old), status=status, ada=path,
                         member=name if files.get(name) else ""))
    write(out / "report_coverage.csv", rows)


def package(folder, out):
    if out.exists() or out.resolve().is_relative_to(BASE.resolve()):
        raise ValueError("Use a new output directory outside the A100 archive")
    out.mkdir(parents=True)
    index = []
    part = 0
    pack = None
    try:
        for name, path in report_files(folder).items():
            content = path.read_bytes()
            if name.removesuffix(".csv") in OPEN:
                (out / name).parent.mkdir(exist_ok=True, parents=True)
                (out / name).write_bytes(content)
                location = ""
            else:
                if not pack or pack.fp.tell() >= 36 * 1024**2:
                    if pack:
                        pack.close()
                    part += 1
                    location = f"tables-{part:02d}.zip"
                    pack = ZipFile(out / location, "x")
                location = Path(pack.filename).name
                pack.writestr(ZipInfo(name), content, compress_type=ZIP_DEFLATED, compresslevel=5)
            index.append(dict(name=name, archive=location, size=len(content), sha256=sha256(content).hexdigest()))
    finally:
        if pack:
            pack.close()
    write(out / "index.csv", index)


def validate(out, *, rebuilt=None, unpack=None):
    rows = read(out / "index.csv")
    names = {q["name"] for q in rows}
    assert rows and len(names) == len(rows)
    if rebuilt is not None:
        files = report_files(rebuilt)
        assert files.keys() == names, files.keys() ^ names
    archives = {q["archive"] for q in rows} - {""}
    opened = {q["name"] for q in rows if not q["archive"]}
    assert {str(p.relative_to(out)) for p in out.rglob("*") if p.is_file()} == archives | opened | {"index.csv"}
    packs = {}
    if unpack:
        if unpack.exists() or unpack.resolve().is_relative_to(BASE.resolve()):
            raise ValueError("Extract into a new, independent directory")
        unpack.mkdir(parents=True)
    try:
        for name in archives:
            assert Path(name).name == name
            pack = packs[name] = ZipFile(out / name)
            assert sorted(pack.namelist()) == sorted(q["name"] for q in rows if q["archive"] == name)
        for q in rows:
            name, member = q["name"], q["archive"]
            assert not Path(name).is_absolute() and ".." not in Path(name).parts and name.endswith(".csv")
            content = packs[member].read(name) if member else (out / name).read_bytes()
            assert int(q["size"]) == len(content) and q["sha256"] == sha256(content).hexdigest(), name
            if rebuilt is not None:
                assert files[name].read_bytes() == content, name
            if unpack:
                dst = unpack / name
                dst.parent.mkdir(parents=True, exist_ok=True)
                dst.write_bytes(content)
    finally:
        for p in packs.values():
            p.close()
    print("Verified", len(rows), "report tables", "against the CPU replay" if rebuilt else "against their digests")


def forecasts():
    """Keep the A100 K2f baseline and the eight original mixture forecasts intact."""
    from experiments.merge import mix_inputs, mix_decode_design
    assert (BASE / "tables/address_predictions.csv").read_bytes() == (
        BASE.parent / "address_predictions_frozen.csv").read_bytes()
    for source, rows, count in (
        (mix_inputs.PRED, mix_inputs.anchors(BASE / "tables"), 6),
        (mix_decode_design.PRED, mix_decode_design.prior(BASE), 2),
    ):
        expected = [{k: str(v) for k, v in row.items()} for row in rows]
        assert len(expected) == count and expected == read(source), source


def full(root, dest, *, jobs=4, publish=False, verbose=False):
    forecasts()
    with TemporaryDirectory(prefix="ada-reports-") as tmp:
        work = Path(tmp) / "analysis"
        tables = populate(root, work)
        scheduling(root, work)
        transfer(root, work)
        rebuild(work, jobs, verbose=verbose)
        if (root / products.SCALED).is_dir():
            launch(work, ["-c", "from experiments.ada.reports import run_scaled; import sys; run_scaled(sys.argv[1])",
                          str(root)], verbose=verbose)
        independent(work, jobs, verbose=verbose)
        if publish:
            package(tables, dest)
        validate(dest, rebuilt=tables)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=HERE / "results")
    parser.add_argument("--out", type=Path, help="Path to report archive, default ROOT/reports")
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--verbose", action="store_true")
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument("--publish", action="store_true", help="Generate a fresh independent archive")
    actions.add_argument("--unpack", type=Path, help="Check the archive and extract all tables, CPU readers skipped")
    actions.add_argument("--check", action="store_true", help="Validate every packaged CSV against index.csv")
    args = parser.parse_args()
    root = args.root.resolve()
    out = args.out or root / "reports"
    if not __debug__ or args.jobs < 1:
        parser.error("Enable assertions and use at least one job")
    if args.check or args.unpack:
        validate(out, unpack=args.unpack)
    else:
        full(root, out, jobs=args.jobs, publish=args.publish, verbose=args.verbose)
