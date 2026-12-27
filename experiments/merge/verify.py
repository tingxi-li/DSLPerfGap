"""Rebuild CSV outputs from raw measurements on CPU in an isolated directory.

No model weights, CUDA, access to remote services, upstream repos or VCS metadata
are needed. By default compare all files in both directions. Use --publish only
to generate tables for your own measurement copy or when adding an analysis.
"""
import argparse
import csv
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from hashlib import file_digest
from pathlib import Path
import os
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

from .build import RESULTS
from .prepare import ROOT, sources

# Entrypoints are explicitly offline. Checks run in separate processes so that
# earlier analyses cannot leave global state or monkey patches behind.
STAGES = {
    "core": [
        "robustness", "preflight", "native_report", "ci_audit", "ci_report",
        "ci_pitch --report", "router_ties --report", "oracle_check --report", "binding_trace", "ledger", "repetitions", "quick", "decision", "exposure", "public_panels", "external", "stability", "precision", "release_record", "origin", "match", "identity", "opportunities",
    ],
    "bridge": ["pilot_bridge","legacy_locality"],
    "rebuild": ["clean_code","clean_extended"],
    "replica": ["robustness --study replication --dest experiments/merge/results/tables/replication", "ledger --replica", "exposure --replica", "stability --replica", "precision --replica", "match --replica", "opportunities --replica"],
    "transport": ["transport_report","transport_bounds"],
    "context": ["context_report"],
    "orders": ["orders --report", "repetitions --actual"],
    "parallel": ["parallel_report"],
    "cross": ["cross_report","cross_effects"],
    "unit": ["air_test_report"],
    "functional": ["functional_report"],
    "int4": ["int4_report"],
    "radix": ["radix_report"],
    "scaled": ["scaled_report"],
    "warp": ["warp_report"],
    "ggml": ["ggml_report"],
    "topk": ["topk_report"],
    "submit": ["submit_report"],
    "suite": ["suite_evidence","suite_report"],
    "ort": ["ort_report"],
    "framework": ["framework_report","fw_evidence","launch_classes"],
    "lineage": ["fw_lineage"],
    "burst": ["burst_report","fw_budgets"],
    "properties": ["properties_report"],
    "geometry": ["geometry_report","geometry_matched"],
    "fw_dispatch": ["fw_dispatch_report","fw_dispatch_pairs"],
    "bias_local": ["bias_local_report"],
    "bias_full": ["bias_full_report","bias_batch"],
    "warper": ["warper_report"],
    "bounds": ["bounds_report"],
    "residency": ["residency_report"],
    "proposals": ["proposals_report"],
    "vtrace": ["vtrace_report","vtrace_budget","launch_classes --vision"],
    "tail_order": ["tail_order_report"],
    "topk_switch": ["topk_switch_report","switch_steps"],
    "pd_rank": ["pd_rank_report"],
    "soft_round": ["soft_round_report","round_listing"],
    "soft_pad": ["soft_pad_report"],
    "soft_scope": ["soft_scope_report"],
    "shift": ["shift_report"],
    "shift_full": ["shift_full_report","shift_budget"],
    "coat": ["coat_report"],
    "rollback": ["rollback_report"],
    "visibility": ["zoo_profile_report"],
    "zoo": ["zoo_report","zoo_contrasts"],
    "spread": ["spread_report"],
    "granule": ["granule_report"],
    "aten": ["aten_report"],
    "lanes": ["lanes_report"],
    "snap": ["snap_report"],
    "packing": ["packing_report"],
    "gat": ["gat_report"],
    "lm": ["lm_report"],
    "chain": ["chain_report"],
    "predecessor": ["predecessor_report"],
    "preceding_inputs": ["preceding_inputs_report"],
    "dispatch_trace": ["dispatch_trace_report"],
    "flash_tiles": ["flash_tiles_report"],
    "backend": ["backend_report"],
    "tuning": ["tuning_report"],
    "decode_split": ["decode_split_report"],
    "decode_heads": ["decode_heads_report"],
    "head_exact": ["head_exact"],
    "review_fix": ["review_fix_report"],
    "split_grid": ["split_grid_report"],
    "decode_history": ["decode_history_report"],
    "soft": ["soft_report"],
    "joint": ["joint_report"],
    "guard": ["guard_report","guard_policy"],
    "score_path": ["score_path_report"],
    "score_fp": ["score_fp_report"],
    "sdpa_internal": ["sdpa_internal_report"],
    "sdpa_link": ["sdpa_link"],
    "catalog": ["flat_catalog_report"],
    "flat": ["flat_report"],
    "family": ["family_report"],
    "address_transfer": ["address_transfer"],
    "checkpoint": ["checkpoint_report"],
    "checkpoint_forward": ["checkpoint_forward_report"],
    "portability": ["budget_portability"],
    "recurrence": ["recurrence"],
    "frontier": ["frontier"],
    "review_coordinates": ["review_coordinates"],
    "later_grid": ["later_grid_report"],
    "charge": ["charge_report"],
    "alerts": ["confirm_budget"],
    "criteria": ["criteria"],
    "simultaneous": ["simultaneous"],
    "order_review": ["order_review"],
    "later_transfer": ["later_transfer"],
    "reviewed": ["review_sources","review_report"],
    "anchors": ["anchors"],
    "augment": ["augment","augment_sum","add_one"],
    "neighbors": ["neighbors_report","neighbors_budget","neighbors_limits"],
    "balanced": ["balanced"],
    "unit_dispatch": ["unit_dispatch_report"],
    "rms_model": ["rms_model_report"],
    "author": ["author_report"],
    "topk_guard": ["topk_guard_report"],
    "accounts": ["account_source","account_report"],
    "landing": ["landing"],
    "later_lineage": ["later_lineage","later_lineage_text","later_lineage_ggml"],
    "timeline": ["timeline_source","timeline_report"],
    "device_review": ["device_review"],
    "divisibility": ["divisibility_report"],
    "tile": ["tile_report"],
    "sites": ["site_report"],
    "stock": ["stock_report"],
    "baselines": ["model_sensitivity"],
    "site_time": ["site_time"],
    "fidelity": ["fidelity"],
    "transfer": ["transfer","transfer_views"],
    "mix": ["mix_report"],
    "mix_decode": ["mix_decode_report"],
    "mix_support": ["support_report"],
    "control_history": ["control_history"],
    "model_pairs": ["model_pairs"],
    "deployment_warnings": ["deployment_warnings"],
    "published_models": ["published_models"],
    "coat_layout": ["coat_layout"],
    "public_chain": ["public_chain"],
    "deployment_budget": ["deployment_budget","deployment_budget_check"],
    "device_model": ["device_model"],
    "position": ["position"],
    "rollout": ["rollout_report"],
    "factor_controls": ["factor_controls"],
    "gn_prefix": ["gn_prefix_report"],
    "traffic": ["traffic_report"],
    "scope": ["scope_report"],
    "pivot": ["pivot_report"],
    "deployment": ["deployment"],
    "awq": ["awq_report"],
    "kv": ["kv_report", "layout_report"],
    "dtype": ["dtype_report"],
    "local": ["graph_report --study rank_local"],
    "index_effect": ["index_effect", "lookup_selection"],
    "iteration": ["iteration_report"],
    "mechanisms": ["mechanisms", "vector_report", "air_support", "host_report", "group_report"],
    "reductions": ["reduction_report","reduction_bounds"],
    "split": ["split_report"],
    "bnb": ["bnb_report"],
    "forward_clock": ["clock_report"],
    "mlp_queue": ["mlp_queue_report"],
    "light": ["light_report"],
    "light_clock": ["light_clock_report"],
    "bags": ["bags_report"],
    "segments": ["segments_report"],
    "sparse_transfer": ["sparse_transfer"],
    "mapping": ["mapping_report"],
    "mapping_rebuild": ["mapping_rebuild"],
    "triplets": ["triplets_report"],
    "greedy": ["greedy_report"],
    "unflagged": ["unflagged_report"],
    "consumer_coverage": ["consumer_coverage"],
    "consumer_warnings": ["consumer_warnings"],
    "consumer_uniform": ["consumer_uniform"],
    "device_panels": ["device_panels"],
    "device_controls": ["device_controls"],
    "device_extra": ["device_extra"],
    "wan": ["vmoba_report"],
    "append": ["append_report"],
    "routing": ["routing_report"],
    "routed": ["routed_report"],
    "trace": ["trace_report"],
    "prefill": ["prefill_report","prefill_compare"],
    "prompt_geometry": ["prompt_geometry_report"],
    "long": ["long_report"],
    "long_transfer": ["long_transfer"],
    "request": ["request_report","request_cost"],
    "binding": ["binding --report"],
    "w8": ["w8_report"],
    "partitions": ["partitions"],
    "devices": ["devices"],
    "index": ["result_index"],
    "interventions": ["interventions"],
    "retention": ["retention"],
    "pilot_overlap": ["pilot_overlap"],
    "width": ["width"],
    "nms": ["nms_report"],
    "nms_spread": ["nms_spread_report"],
    "nms_rank": ["nms_rank_report"],
    "nms_models": ["nms_detector_report","nms_eligibility","nms_peak","nms_sensitivity"],
    "nms_cap": ["nms_cap_report","nms_peak --replication"],
    "nms_heap": ["nms_heap_report"],
    "nms_offset": ["nms_offset_report"],
    "rq_evidence": ["rq_evidence"],
    "integrity": ["audit --sm 1215 --mem 1215"],
}
PARENTS = {
    "bridge": ["core"],
    "transport": ["core"],
    "lineage": ["framework"],
    "burst": ["framework"],
    "bias_full": ["bias_local"],
    "vtrace": ["framework"],
    "shift_full": ["shift"],
    "properties": ["framework"],
    "factor_controls": ["divisibility","tile","rollout"],
    "context": ["core"],
    "orders": ["core"],
    "topk": ["ggml"],
    "submit": ["topk"],
    "suite": ["topk"],
    "zoo": ["visibility"],
    "spread": ["zoo"],
    "snap": ["lanes"],
    "packing": ["lanes"],
    "gat": ["snap"],
    "chain": ["aten", "lanes", "lm"],
    "predecessor": ["chain"],
    "preceding_inputs": ["ggml", "ort"],
    "dispatch_trace": ["lm"],
    "backend": ["flash_tiles"],
    "tuning": ["backend"],
    "decode_split": ["backend"],
    "decode_heads": ["decode_split"],
    "head_exact": ["decode_heads"],
    "split_grid": ["review_fix"],
    "decode_history": ["review_fix"],
    "checkpoint_forward": ["checkpoint"],
    "long_transfer": ["long"],
    "score_fp": ["score_path"],
    "sdpa_link": ["score_fp","sdpa_internal"],
    "flat": ["catalog"],
    "family": ["catalog"],
    "address_transfer": ["flat","family"],
    "portability": ["core", "replica", "ggml", "ort", "aten"],
    "recurrence": ["ort", "aten", "lm", "soft", "joint"],
    "frontier": ["portability", "lanes", "lm"],
    "review_coordinates": ["frontier"],
    "later_grid": ["review_coordinates"],
    "charge": ["frontier"],
    "alerts": ["frontier"],
    "criteria": ["alerts"],
    "simultaneous": ["alerts"],
    "order_review": ["predecessor", "preceding_inputs", "charge"],
    "later_transfer": ["frontier", "zoo", "flat", "guard", "score_fp", "gat", "backend"],
    "reviewed": ["frontier"],
    "anchors": ["reviewed"],
    "augment": ["framework","reviewed"],
    "neighbors": ["framework","reviewed"],
    "balanced": ["neighbors","augment"],
    "unit_dispatch": ["neighbors"],
    "rms_model": ["balanced","unit_dispatch"],
    "triplets": ["neighbors","light"],
    "light_clock": ["light"],
    "author": ["neighbors"],
    "forward_clock": ["bnb"],
    "mlp_queue": ["bnb"],
    "accounts": ["reviewed"],
    "landing": ["frontier"],
    "later_lineage": ["landing","reviewed"],
    "timeline": ["accounts", "landing"],
    "device_review": ["frontier"],
    "device_panels": ["neighbors","light","greedy"],
    "device_controls": ["triplets","unit_dispatch","rms_model"],
    "device_extra": ["coat","unflagged","light_clock","bags","segments"],
    "sparse_transfer": ["bags","segments"],
    "site_time": ["sites", "baselines"],
    "fidelity": ["baselines"],
    "transfer": ["core", "baselines"],
    "mix": ["baselines"],
    "mix_decode": ["backend"],
    "mix_support": ["mix"],
    "control_history": ["mix", "mix_decode", "tuning"],
    "model_pairs": ["transfer", "later_transfer"],
    "deployment_warnings": ["model_pairs", "frontier"],
    "published_models": ["deployment_warnings","augment","warper","bias_full","coat"],
    "public_chain": ["published_models","author"],
    "coat_layout": ["coat"],
    "unflagged": ["reviewed","framework"],
    "consumer_coverage": ["published_models","unflagged","rms_model"],
    "consumer_warnings": ["consumer_coverage","public_chain"],
    "consumer_uniform": ["consumer_coverage"],
    "deployment_budget": ["deployment_warnings"],
    "device_model": ["model_pairs", "mix", "mix_decode"],
    "pivot": ["scope"],
    "deployment": ["scope", "baselines"],
    "devices": ["core", "replica", "baselines"],
    "index": ["simultaneous", "review_coordinates", "reviewed", "transport"],
    "interventions": ["index", "model_pairs", "later_grid", "topk", "granule", "rollback", "soft", "joint"],
    "retention": ["index"],
    "pilot_overlap": ["bridge","index"],
    "width": ["retention"],
    "nms_spread": ["nms"],
    "rq_evidence": ["retention", "interventions", "core", "replica", "augment", "neighbors"],
}


def sha(file):
    with file.open("rb") as source:
        return file_digest(source, "sha256").hexdigest()


def populate(root, dest):
    for p in sources():
        output = dest/p.relative_to(ROOT)
        output.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(p, output)
    output = dest/RESULTS.relative_to(ROOT)
    # Never use archival failures from the host checkout for a new replica.
    for name in ("backend","tuning","mix","mix_decode","clock_preflight",
                 "neighbors_preflight","coat_preflight","mlp_preflight","light_preflight","greedy_preflight",
                 "unit_dispatch_preflight","rms_model_preflight","triplets_preflight","unflagged_preflight",
                 "light_clock_preflight","bags_preflight","segments_preflight","mapping_preflight"):
        archived=root.parent/"attempts"/name
        if archived.is_dir():
            shutil.copytree(archived,output.parent/"attempts"/name)
    output.mkdir()
    # pathlib.rglob skips directory symlinks. Integrity checks must traverse
    # the full tree. Copying also isolates raw measurements from writes.
    for p in root.iterdir():
        if p.name == "tables":
            continue
        if p.is_dir():
            shutil.copytree(p,output/p.name,copy_function=shutil.copyfile)
        else:
            shutil.copyfile(p,output/p.name)
    (output/"tables").mkdir()
    return output/"tables"


def ordered(stages):
    # Take the full dependency closure. STAGES is already in build order.
    needed = set(stages)
    queue = list(needed)
    while queue:
        for parent in PARENTS.get(queue.pop(), ()):
            if parent not in needed:
                needed.add(parent)
                queue.append(parent)
    return [name for name in STAGES if name in needed]


def snapshot_stages():
    names = Path(__file__).with_name("a100_stages.txt").read_text().split()
    assert names and names == ordered(names), "A100 stage list must be complete and topologically sorted"
    return names


def commands(stages):
    for stage in ordered(stages):
        for cmd in STAGES[stage]:
            yield cmd.split()


def dispatch(stages, jobs, execute):
    """Run independent stages concurrently, keeping each stage in declared module order."""
    if jobs < 1:
        raise ValueError("jobs must be positive")
    pending = ordered(stages)
    if jobs == 1:
        for stage in pending:
            execute(stage)
        return
    ready = set()
    active = {}
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        while pending or active:
            for name in pending.copy():
                if len(active) >= jobs:
                    break
                if ready.issuperset(PARENTS.get(name, ())):
                    active[pool.submit(execute, name)] = name
                    pending.remove(name)
            if not active:
                raise RuntimeError(f"unresolved stage dependencies {pending}")
            finished, _ = wait(active, return_when=FIRST_COMPLETED)
            for task in finished:
                task.result()
                ready.add(active.pop(task))


def rebuild(dest, stages, verbose, jobs=1):
    env = dict(os.environ, PYTHONPATH=str(dest), PYTHONDONTWRITEBYTECODE="1", PYTHONHASHSEED="123",
               PYTHONNOUSERSITE="1", MERGE_DATA=str(dest/"no_assets"), MERGE_CACHE=str(dest/"no_cache"),
               PILOT_DATA=str(dest/"no_pilot_assets"), CUDA_VISIBLE_DEVICES="", OPENBLAS_NUM_THREADS="1",
               HF_HUB_OFFLINE="1")
    def execute(stage):
        for member in STAGES[stage]:
            module, *args = member.split()
            command = [sys.executable, "-m", "experiments.merge."+module, *args]
            print("Recompute " + " ".join(command[2:]), flush=True)
            done = subprocess.run(command, cwd=dest, env=env, capture_output=True, text=True)
            if verbose or done.returncode:
                print(done.stdout, end="")
                print(done.stderr, end="", file=sys.stderr)
            done.check_returncode()
    dispatch(stages, jobs, execute)


def inventory(folder):
    return {p.relative_to(folder): sha(p) for p in sorted(folder.rglob("*")) if p.is_file()}


def describe(a, b):
    try:
        with a.open() as f, b.open() as g:
            x, y = csv.reader(f), csv.reader(g)
            header, expected = next(x), next(y)
            if header != expected:
                return "different column names"
            for line, (row, reference) in enumerate(zip(x, y, strict=True), start=2):
                if row != reference:
                    fields = [h for h, c, d in zip(header, row, reference) if c != d]
                    return f"first difference on row {line}, columns {fields[:8]}"
    except (UnicodeDecodeError, csv.Error, ValueError, StopIteration):
        pass
    return "different bytes or number of rows"


def compare(found, expected, subset):
    output, archived = inventory(found), inventory(expected)
    assert output, "no results"
    errors = []
    for file, digest in output.items():
        if file not in archived:
            errors.append(f"{file} absent from archive")
        elif archived[file] != digest:
            errors.append(f"{file} "+describe(found/file, expected/file))
    if not subset:
        for name in sorted(set(archived)-set(output)):
            errors.append(f"{name} absent from computation")
    if errors:
        raise ValueError("\n".join(errors))
    print("Byte-identical tables", len(output))


def main(args):
    if not __debug__:
        raise RuntimeError("Assertions are required")
    full = args.stage is None
    with TemporaryDirectory(prefix="merge-recompute-") as folder:
        root = Path(folder)
        found = populate(args.root, root)
        rebuild(root, snapshot_stages() if args.a100 else args.stage or STAGES, args.verbose, args.jobs)
        expected = args.root/"tables"
        if args.publish:
            # Never copy any raw logs or remove existing files.
            for key in inventory(found):
                target = expected/key
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(found/key, target)
        compare(found, expected, not full)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--stage", nargs="+", choices=STAGES)
    mode.add_argument("--a100", action="store_true", help="Compare every table of the completed A100 archive in both directions")
    p.add_argument("--root", type=Path, default=RESULTS)
    p.add_argument("--jobs", type=int, default=1, help="Maximum CPU analysis subprocesses, default 1")
    p.add_argument("--verbose", action="store_true")
    p.add_argument("--publish", action="store_true", help="Populate tables with recomputed files")
    main(p.parse_args())
