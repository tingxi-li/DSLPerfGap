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
    for run in range(3):
        for name, args in jobs:
            yield Job(group, module, (*args, "--run", run), f"{module}/{name}-{run}")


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
    yield from repeated("rollout", "rollout", [(m, ("--model",m)) for m in ("resnet","bit","unet")])
    yield from repeated("testgrid", "air_tests", [("grid", ())])
    yield from repeated("testgrid", "functional", [(str(p), ("--pr", p)) for p in (952, 12858, 12859)])
    yield from repeated("pivot", "pivot", [(m, ("--model", m)) for m in ("grid","tiny","qwen")])
    yield from repeated("parallel", "parallel", [("grid", ())])
    yield from repeated("int4", "int4", [("grid", ())])
    yield from repeated("radix", "radix", [(m, ("--panel",m)) for m in ("reported","functional","controlled")])
    yield from repeated("warp", "warp", [(str(p), ("--pr",p)) for p in (11279,11623,11827,11974,12665,13406)])
    yield from repeated("ggml", "ggml", [(str(p), ("--pr",p))
                                         for p in (10441,15132,15715,18343,18362,18930,25929,28713,33137)])
    yield from repeated("ggml", "ggml_scan", [("scan", ())])
    yield from repeated("divisibility", "divisibility", [("grid", ())])
    yield from repeated("tile", "tile", [("grid", ())])
    yield from repeated("binding", "binding", [("sweep", ())])
    yield from repeated("wan", "vmoba", [("wan", ())])
    for name, cases in (("append", ("588", "3524", "stack")), ("routing", ("29354", "39016", "dev"))):
        yield from repeated(name, name, [(w, ("--which", w)) for w in cases])
    yield from repeated("prefill", "prefill", [(m, ("--model", m)) for m in ("grid", "q25_3", "tiny")])
    yield from repeated("long", "long_prompt", [(m, ("--model",m)) for m in ("grid","q25_3","q3","smol17")])
    yield Job("extras", "extras")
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
        wan = job.module == "vmoba"
        print(f"[{job.group}]", 'PYTHONPATH="$MERGE_DATA/wan:$PYTHONPATH"' if wan else "",
              shlex.join(cmd), flush=True)
        if not opts.run:
            continue
        path = job.path()
        if path and completed(path):
            print("Already complete", path, flush=True)
            continue
        env = os.environ.copy()
        if wan:
            env["PYTHONPATH"] = os.path.join(env["MERGE_DATA"], "wan")+os.pathsep+env["PYTHONPATH"]
        subprocess.run(cmd, env=env, cwd=ROOT, check=True)
        if path and not completed(path):
            raise RuntimeError(f"No complete record in {path}")


if __name__ == "__main__":
    main()
