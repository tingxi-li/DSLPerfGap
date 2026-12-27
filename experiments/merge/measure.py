"""Run the A100 protocol in a new measurement copy. Default mode prints commands.

The original study grew in stages. This is a dependency order for new
replications. It preserves measurement schedules within each experiment.
The initial rejected reference and withdrawn PR are never rerun.
"""
from argparse import ArgumentParser
from dataclasses import dataclass
import os
from pathlib import Path
import shlex
import subprocess
import sys

from .build import RESULTS
from .cohort import completed
from .design import NEW, PRIOR
from .prepare import ROOT, check


@dataclass(frozen=True)
class Job:
    group: str
    module: str
    args: tuple = ()
    target: str = ""

    def command(self):
        return [sys.executable, "-u", "-m", "experiments.merge."+self.module, *map(str, self.args)]

    def path(self):
        if not self.target:
            return None
        return RESULTS/(self.target+".jsonl.gz")


def repeated(group, module, jobs):
    output={"mix_forward":"mix","backend_fixed":"backend","tuning_control":"tuning"}.get(module,module)
    for run in range(3):
        for name, args in jobs:
            yield Job(group, module, (*args, "--run", run), f"{output}/{name}-{run}")


def jobs():
    first = tuple(i for i in NEW+PRIOR if i not in (79, 105))
    yield Job("released", "cohort", ("--run", 0, "--only", *first))
    yield Job("released", "cohort", ("--run", 0, "--only", 79, 105))
    yield Job("released", "cohort", ("--run", 1, 2))
    for module in ("fg_bench", "fi_bench", "lineage_bench", "native_bench", "replication_bench"):
        yield Job("probe", module, ("--probe",))
    yield Job("probe", "oracle_check", target="oracle/int8")
    yield Job("probe", "preflight")
    yield Job("history", "fi_bench")
    yield Job("history", "fg_bench", ("--checked", RESULTS/"preflight"))
    yield Job("history", "native_bench")
    yield Job("history", "lineage_bench", ("--checked", RESULTS/"check_lineage"))
    yield Job("history", "replication_bench", ("--checked", RESULTS/"check_replication"))
    yield Job("gates", "robustness")
    yield Job("gates", "native_report")
    yield Job("cross", "cross")
    yield Job("gates", "robustness", ("--study", "replication", "--dest", RESULTS/"tables/replication"))
    yield from repeated("ci", "ci_router", [("router", ())])
    yield Job("ci", "router_ties", target="router_checks/ids")
    yield from repeated("ci", "ci_pitch", [("rms", ())])
    yield Job("models", "execute")
    yield from repeated("iteration","iteration",[(m,("--model",m)) for m in ("grid","tiny","qwen")])
    yield from repeated("dtype","cache_dtype",[("mixed",())])
    yield from repeated("transport","transport",[(str(i),("--id",i)) for i in (8,41,56,106,111,116)])
    yield from repeated("traffic","traffic",[(f"{phase}-{m}",("--phase",phase,"--model",m))
                                             for phase in ("local","full") for m in ("q3","qwen")])
    yield from repeated("gn_prefix","gn_prefix",[(m,("--model",m)) for m in ("resnet","bit","unet")])
    yield from repeated("rollout", "rollout", [(m, ("--model",m)) for m in ("resnet","bit","unet")])
    yield from repeated("testgrid", "air_tests", [("grid", ())])
    yield from repeated("testgrid", "functional", [(str(p), ("--pr", p)) for p in (952, 12858, 12859)])
    yield from repeated("pivot", "pivot", [(m, ("--model", m)) for m in ("grid","tiny","qwen")])
    yield from repeated("parallel", "parallel", [("grid", ())])
    yield from repeated("int4", "int4", [("grid", ())])
    yield from repeated("radix", "radix", [(m, ("--panel",m)) for m in ("reported","functional","controlled")])
    yield from repeated("scaled", "scaled", [(m, ("--panel",m)) for m in ("tests","bounded")])
    yield from repeated("warp", "warp", [(str(p), ("--pr",p)) for p in (11279,11623,11827,11974,12665,13406)])
    yield from repeated("ggml", "ggml", [(str(p), ("--pr",p))
                                         for p in (10441,15132,15715,18343,18362,25929,28713,33137)])
    yield from repeated("ggml", "ggml_scan", [("scan", ())])
    yield Job("topk","topk",("--panel","test","--run",0),"topk/test-0")
    yield from repeated("topk", "topk", [(m, ("--panel",m)) for m in ("launcher","perf")])
    yield from repeated("suite","suite",[(str(p),("--pr",p)) for p in (33137,28713)])
    yield from repeated("submit","submit",[("sub",())])
    yield from repeated("ort","ort",[("ort",())])
    from .framework_design import GROUPS as framework_panels
    yield from repeated("framework","framework",[(g,("--group",g)) for g in framework_panels])
    yield from repeated("burst","burst",[(g,("--group",g)) for g in framework_panels])
    yield from repeated("properties","properties",[(g,("--group",g)) for g in framework_panels])
    yield from repeated("geometry","geometry",[(str(p),("--pr",p)) for p in (72225,72623)])
    yield from repeated("fw_dispatch","fw_dispatch",[(str(p),("--pr",p)) for p in (38602,78321,78409)])
    from .bounds_design import PARTS as bounds_parts
    yield from repeated("bounds","bounds",[(g,("--part",g)) for g in bounds_parts])
    from .residency_design import GROUPS as occupancy_groups
    yield from repeated("residency","residency",[(g,("--group",g)) for g in occupancy_groups])
    from .proposal_design import CASES as proposal_groups
    yield from repeated("proposals","proposals",[(g,("--group",g)) for g in proposal_groups])
    from .tail_order_design import PRS as tail_prs
    yield from repeated("tail_order","tail_order",[(str(p),("--pr",p)) for p in tail_prs])
    yield from repeated("topk_switch","topk_switch",[("45312",())])
    yield from repeated("pd_rank","pd_rank",[("41296",())])
    from .vtrace_design import models as trace_models
    yield from repeated("vtrace","vtrace",[(m,("--model",m)) for m in trace_models()])
    from .shift_design import MODELS as shift_models
    for module in ("shift","shift_full","soft_scope"):
        yield from repeated(module,module,[(m,("--model",m)) for m in shift_models])
    yield from repeated("soft_round","soft_round",[("g06n",())])
    yield from repeated("soft_pad","soft_pad",[("g06n",())])
    from .warper_design import KEYS as warper_keys
    yield from repeated("warper","warper",[(k,("--model",k)) for k in warper_keys])
    from .bias_design import models as bias_models
    for module in ("bias_local","bias_full"):
        yield from repeated(module,module,[(m,("--model",m)) for m in bias_models()])
    yield from repeated("rollback","rollback",[("tile",())])
    yield Job("zoo","zoo_profile",target="zoo_profile/profile")
    yield from repeated("zoo","zoo_replay",[(str(i),("--entry",i)) for i in (3,10,159,167,171)])
    yield from repeated("spread","spread",[("t5",())])
    yield from repeated("aten","aten",[(str(i),("--pr",i)) for i in
                                         (38557,46170,67977,70271,83971,107287,122970,144679)])
    yield from repeated("joint","joint",[("joint",())])
    yield from repeated("guard","guard",[(m,("--model",m)) for m in ("resnet","bit","unet")])
    yield from repeated("soft","soft",[(str(i),("--pr",i)) for i in (122970,144679)])
    yield from repeated("lanes","lanes",[(str(i),("--pr",i)) for i in
                                        (43354,97090,103314,115013,125362,151917,152380)])
    yield from repeated("snap","snap",[("rows",())])
    yield from repeated("packing","packing",[("masks",())])
    yield from repeated("gat","gat",[("cora",())])
    yield from repeated("lm","lm",[(str(i),("--pr",i)) for i in
                                    (3356,3465,3510,3814,4056,4140,4153,4529)])
    yield from repeated("flash_tiles","flash_tiles",[("tiles",())])
    yield from repeated("mix","mix_forward",[(k,("--model",k)) for k in ("resnet","tiny","qwen")])
    yield from repeated("mix_support","mix_support",[("qwen",())])
    yield from repeated("mix_decode","mix_decode",[("q3",())])
    yield from repeated("backend","backend_fixed",[(k,("--model",k)) for k in ("q3","qwen")])
    yield from repeated("tuning","tuning_control",[(k,("--model",k)) for k in ("q3","qwen")])
    yield from repeated("decode_split","decode_split",[(k,("--model",k)) for k in ("qwen","q3")])
    yield from repeated("decode_heads","decode_heads",[("qwen",())])
    yield from repeated("review_fix","review_fix",[("review",())])
    yield from repeated("split_grid","split_grid",[("grid",())])
    yield from repeated("decode_history","decode_history",[("history",())])
    yield from repeated("chain","chain",[(s,("--source",s)) for s in ("lm","aten","lanes")])
    yield from repeated("predecessor","predecessor",[(s,("--source",s)) for s in ("lm","aten","lanes")])
    yield from repeated("preceding_inputs","preceding_inputs",[(s,("--source",s)) for s in ("ggml","ort")])
    yield from repeated("dispatch_trace","dispatch_trace",[(m,("--model",m)) for m in ("gptoss","qwen3moe","qwen36","dsv2lite")])
    yield from repeated("score_path","score_path",[(k,("--model",k)) for k in ("p70","pythia","qwen","q3")])
    yield from repeated("score_fp","score_fp",[(k,("--model",k)) for k in ("p70","pythia","qwen","q3")])
    yield from repeated("flat","flat",[(m,("--model",m)) for m in
                                         ("swint","swins","swin","swin2t","maxvit","convnext")])
    yield from repeated("sdpa_internal","sdpa_internal",[("qwen",())])
    from .family_frame import selected as class_models
    yield from repeated("family","family",[(m,("--model",m)) for m in class_models()])
    yield from repeated("granule","granule",[("group",())])
    yield from repeated("divisibility", "divisibility", [("grid", ())])
    yield from repeated("tile", "tile", [("grid", ())])
    yield from repeated("binding", "binding", [("sweep", ())])
    yield from repeated("wan", "vmoba", [("wan", ())])
    for name, cases in (("append", ("588", "3524", "stack")), ("routing", ("29354", "39016", "dev"))):
        yield from repeated(name, name, [(w, ("--which", w)) for w in cases])
    yield from repeated("prefill", "prefill", [(m, ("--model", m)) for m in ("grid", "q25_3", "tiny")])
    yield from repeated("checkpoint_forward","checkpoint_forward",[("files",())])
    yield from repeated("prompt_geometry","prompt_geometry",[("geometry",())])
    yield from repeated("long", "long_prompt", [(m, ("--model",m)) for m in ("grid","q25_3","q3","smol17")])
    yield Job("extras", "extras")
    yield Job("neighbors", "neighbors_suite", ("--smoke",))
    yield Job("neighbors", "neighbors_suite")
    yield Job("author", "author_orders")
    yield Job("topk_guard", "topk_guard", (), "topk_guard/40941")
    yield Job("coat", "coat_suite", ("--smoke",))
    yield Job("coat", "coat_suite")
    yield Job("forward_clock", "clock_suite", ("--smoke",))
    yield Job("forward_clock", "clock_suite")
    yield Job("mlp_queue", "mlp_queue_suite", ("--smoke",))
    yield Job("mlp_queue", "mlp_queue_suite")
    yield Job("light", "light_suite", ("--smoke",))
    yield Job("light", "light_suite")
    yield Job("light_clock", "light_clock_suite", ("--smoke",))
    yield Job("light_clock", "light_clock_suite")
    yield Job("greedy", "greedy_suite", ("--smoke",))
    yield Job("greedy", "greedy_suite")
    yield Job("unit_dispatch", "unit_dispatch_suite", ("--smoke",))
    yield Job("unit_dispatch", "unit_dispatch_suite")
    yield Job("rms_model", "rms_model_suite", ("--smoke",))
    yield Job("rms_model", "rms_model_suite")
    yield Job("unflagged", "unflagged_suite", ("--smoke",))
    yield Job("unflagged", "unflagged_suite")
    yield Job("triplets", "triplets_suite", ("--smoke",))
    yield Job("triplets", "triplets_suite")
    yield Job("bags", "bags_suite", ("--smoke",))
    yield Job("bags", "bags_suite")
    yield Job("segments", "segments_suite", ("--smoke",))
    yield Job("segments", "segments_suite")
    yield from repeated("routed", "routed_models", [
        (f"{pr}-{m}", ("--pr", pr, "--model", m))
        for pr in (29354, 39016) for m in ("olmoe", "qwenmoe")])
    yield from repeated("trace", "trace_workload", [
        (m, ("--model", m)) for m in ("gptoss", "qwen36", "dsv2lite", "qwen3moe")])
    yield from repeated("request", "request", [
        (m, ("--model", m)) for m in ("tiny", "q25_3", "q3", "smol17")])
    yield from repeated("w8", "w8", [
        (key,("--model",key)) for key in ("w8l1","w8q15","w8l8")])
    yield Job("context", "context")
    yield Job("orders", "orders")
    from .nms_assets import MODELS as detectors
    yield from repeated("nms", "nms_bench", [(k,("--panel",k)) for k in ("public","ordinary","batched")])
    yield from repeated("nms_spread", "nms_spread", [("shift",())])
    from .later_grid_plan import FRAME as crossed_changes
    yield from repeated("later_grid","later_grid",[(str(p),("--pr",p)) for p in crossed_changes])
    yield from repeated("nms_rank", "nms_rank", [("cases",())])
    yield from repeated("nms_models", "nms_models", [(k,("--model",k)) for k in detectors])
    yield from repeated("nms_cap", "nms_cap", [("faster",())])
    from .nms_offset_plan import STUDIES as records
    for label in records:
        yield Job("nms_offset","nms_offset",("--study",label),f"nms_offset/{label}")
    from .nms_heap_plan import processes as heap_order
    for r in range(3):
        for mode in heap_order(r):
            yield Job("nms_heap","nms_heap",("--run",r,"--mode",mode),f"nms_heap/{mode}-{r}")


def main():
    tasks = list(jobs())
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--group", nargs="+", choices=tuple(dict.fromkeys(j.group for j in tasks)))
    parser.add_argument("--run", action="store_true", help="Execute under locked.sh")
    opts = parser.parse_args()
    if opts.run:
        if (RESULTS/"clock_check.txt").exists() or (RESULTS/"initial_native").exists():
            raise FileExistsError("Archived results present. Use prepare copy first.")
        check()
        if os.environ.get("SM_MHZ") != "1215" or os.environ.get("MEM_MHZ") != "1215":
            raise RuntimeError("Run inside locked.sh on the A100 with the recorded clock target")
        name = subprocess.check_output(["nvidia-smi", "-i", "0", "--query-gpu=name",
                                        "--format=csv,noheader"], text=True).strip()
        if name != "NVIDIA A100-SXM4-40GB":
            raise RuntimeError(f"{name} needs a separate port and protocol")
    for job in tasks:
        if opts.group and job.group not in opts.group:
            continue
        cmd = job.command()
        extra = {"vmoba":"wan","snap":"pyg","gat":"pyg"}.get(job.module)
        print(f"[{job.group}]", f'PYTHONPATH="$MERGE_DATA/{extra}:$PYTHONPATH"' if extra else "",
              shlex.join(cmd), flush=True)
        if not opts.run:
            continue
        path = job.path()
        if path and completed(path):
            print("Already complete", path, flush=True)
            continue
        env = os.environ.copy()
        if extra:
            env["PYTHONPATH"] = os.path.join(env["MERGE_DATA"],extra)+os.pathsep+env["PYTHONPATH"]
        subprocess.run(cmd, env=env, cwd=ROOT, check=True)
        if path and not completed(path):
            raise RuntimeError(f"No complete record in {path}")


if __name__ == "__main__":
    main()
