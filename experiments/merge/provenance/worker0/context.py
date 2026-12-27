"""Hold inputs fixed to separate timing mode and immediate data reuse.

Use one fresh process per PR and pass. Only compare complete, numerically
valid measurements. Context-specific errors do not alter the primary frame.
"""
import argparse
from contextlib import nullcontext
import gc
import json
import math
from pathlib import Path
import random
import subprocess
import sys
import time
import traceback

import numpy as np

from .analyze import schema, DEFAULT
from .build import HERE, RESULTS, CACHE
from .cohort import completed
from .design import read
from .fg_bench import SIDES
from .graph_nodes import node_types

ARMS = ("cohort","dispatch","history","lineage","native")
ROOT = RESULTS/"context"
MODES = ("direct","evict","repeat")
NAMES = ("old","new","aa")
FILES = ("context.py","CONTEXT.md","graph_nodes.py","analyze.py","stats.py")


def complete_prs(tables, arms):
    selected = []
    for filename in ("prs.csv","native_prs.csv"):
        if filename == "native_prs.csv" and "native" not in arms:
            continue
        if filename == "prs.csv" and set(arms) == {"native"}:
            continue
        for row in read(tables/filename):
            arm, i = row["study"], int(row["id"])
            if arm not in arms or row["complete"]!="1":
                continue
            if (arm,i) != ("cohort",139):
                selected.append((arm,i))
    assert selected and len(set(selected))==len(selected)
    return selected


def schedule(arm, i, r):
    if arm == "native":
        from .native_design import generate
        inputs = generate(i)
        base = [x for x in inputs if x["documented"]]
        other = [x for x in inputs if not x["documented"]]
    else:
        base0, *other = schema(arm)[1][i].values()
        assert int(base0["minimum"])==0
        base = [base0]
    random.Random(92451+100000*r+i).shuffle(other)
    return base+other


def reset_seed(seed):
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def stage(arm, i):
    from . import cohort, fg_bench, fi_bench, lineage_bench, native_bench
    if arm == "cohort":
        cohort.setup(i)
    return dict(cohort=cohort,history=fg_bench,dispatch=fi_bench,
                lineage=lineage_bench,native=native_bench)[arm]


def source_pair(arm, i):
    if arm == "cohort":
        from .cohort import load_case
        return load_case(i), {}
    from experiments.pilot.assets import digest
    sources, meta = {}, {}
    if arm == "dispatch":
        from .fi_build import load, path_for
        from .fi_bench import make
        for name,side in SIDES.items():
            sources[name] = (load(i,side),nullcontext)
            meta[name] = digest(Path((path_for(i,side)/"so.txt").read_text().strip()))
    elif arm == "native":
        from .native_build import load_one, ROOT as FOLDER
        from .native_bench import make
        for name,side in SIDES.items():
            sources[name] = (load_one(i,side),nullcontext)
            meta[name] = digest(Path((FOLDER/f"nx_{i}_{side}"/"so.txt").read_text().strip()))
    elif arm == "history":
        from .fg_ops import make
        from .gems_loader import Revision
        from .snapshots import history
        meta = history()[i]
        for name,side in SIDES.items():
            src = Revision(meta, side, CACHE/"fg"/meta[side])
            sources[name] = (src.mod,src.selected)
    elif arm == "lineage":
        from .lineage_ops import make
        from .lineage_loader import Revision
        from .lineage_design import changes
        row = changes()[i]
        for name,side in SIDES.items():
            src = Revision(row,side)
            sources[name] = (src.mod,src.selected)
            meta[name] = src.hashes
    else:
        raise KeyError(arm)
    return (make,sources), meta


def changed(base, work, path=""):
    import torch
    if isinstance(base, torch.Tensor):
        if not torch.equal(base,work):
            yield path, (work,base)
    elif isinstance(base,dict):
        for k in base:
            yield from changed(base[k],work[k],path+"/"+str(k))
    elif isinstance(base,(tuple,list)):
        for j,(x,y) in enumerate(zip(base,work,strict=True)):
            yield from changed(x,y,path+"/"+str(j))


class Released:
    select = staticmethod(lambda arm:nullcontext())

    def __init__(self, loaded, i, row, seed):
        from .cohort import chunk_check
        from experiments.pilot.external import clean
        util, infra, funcs, _ = loaded
        w = infra.FULL_WORKLOADS[int(row["index"])]
        assert w.name == row["name"]
        reset_seed(seed)
        base = infra.generate_inputs(w,device="cuda")
        initial = util.clone_args(base)
        gold = util.invoke(funcs["old"],initial)
        del initial
        work = util.clone_args(base)
        self.jobs = {k:lambda f=f:util.invoke(f,work) for k,f in funcs.items()}
        self.check = lambda actual:clean(chunk_check(util,gold,actual))
        # Discover writes of both paths, before capturing or reusing tensors.
        self.copies = {}
        for name in SIDES:
            self.jobs[name]()
            self.copies.update(changed(base,work))
            self.restore()
        self.jobs["aa"] = self.jobs["old"]

    def restore(self):
        for target,source in self.copies.values():
            target.copy_(source)


class History:
    def __init__(self, loaded, i, row, seed):
        from .fg_bench import compare
        make,sources = loaded
        self.jobs,self.contexts,self.copies = {},{},{}
        for k in NAMES:
            reset_seed(seed)
            name = k if k != "aa" else "old"
            mod,self.contexts[k] = sources[name]
            fn,ref = make(i,json.loads(row["params"]),mod,SIDES[name])
            if k=="old":
                gold = ref()
            self.jobs[k] = fn
        self.check = lambda actual:compare(actual,gold)

    def select(self,arm):
        return self.contexts[arm]()

    def restore(self):
        pass


def prepare(run, case):
    import torch
    results = {}
    run.write("restore", keys=sorted(case.copies))
    for k in run.order(NAMES):
        with case.select(k):
            f = case.jobs[k]
            for _ in range(3):
                case.restore()
                out = f()
            direct = case.check(out)
            del out
            case.restore()
            kinds = node_types(f)
            case.restore()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph,stream=torch.cuda.current_stream()):
                y = f()
            case.restore()
            graph.replay()
            graph_check = case.check(y)
            run.write("check",phase="warm",arm=k,direct=direct,graph=graph_check,kinds=kinds,
                      valid=bool(kinds and direct["passed"] and graph_check["passed"]))
            results[k] = (graph.replay,y)
    if isinstance(case,History):
        from .fg_bench import compare
        for k in ("new","aa"):
            test = compare(results[k][1],results["old"][1])
            run.write("agreement",phase="warm",arm=k,valid=test["passed"],info=test)
    return results


def measure(run,case,graphs,mode):
    import torch
    from experiments.pilot.common import telemetry
    order = [run.order(NAMES) for _ in range(31)]
    samples = {k:[] for k in NAMES}
    a,b = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    for event in (a,b):
        event.record()
    direct = mode=="direct"
    final = {}
    for j,seq in enumerate(order):
        for k in seq:
            with (case.select(k) if direct else nullcontext()):
                call = case.jobs[k] if direct else graphs[k][0]
                case.restore()
                # Keep resets, preparation and device delay out of the event.
                torch.cuda._sleep(1_000_000)
                if mode=="repeat":
                    call()
                    case.restore()
                else:
                    run.scratch.fill_(j)
                a.record()
                result = call()
                b.record()
                b.synchronize()
                dt = a.elapsed_time(b)*1000.
                assert math.isfinite(dt) and dt>0
                samples[k].append(round(dt,6))
                if j==30:
                    y = result if direct else graphs[k][1]
                    check = case.check(y)
                    if isinstance(case, History):
                        final[k] = y
                    del y
                    run.write("check",phase=mode,arm=k,valid=check["passed"],info=check)
                del result
    if isinstance(case, History):
        from .fg_bench import compare
        for k in ("new", "aa"):
            test = compare(final[k],final["old"])
            run.write("agreement",phase=mode,arm=k,valid=test["passed"],info=test)
    run.write("time",phase=mode,order=order,samples=samples,hw=telemetry())


def trial(log,arm,i,row,seed,loaded):
    case = (Released if arm=="cohort" else History)(loaded,i,row,seed)
    graphs = prepare(log,case)
    for mode in log.order(MODES):
        measure(log,case,graphs,mode)


def worker(arm,i,r,path,smoke=False):
    mod = stage(arm,i)
    import torch
    from experiments.pilot.common import session, telemetry
    from experiments.pilot.assets import REV
    use = nullcontext
    if arm=="dispatch":
        import tvm_ffi
        use = tvm_ffi.use_torch_stream
    seed = 260000000 + r*90000000 + ARMS.index(arm)*16000000 + i*200
    code = [str(HERE/f) for f in mod.FILES+FILES]
    if arm=="cohort":
        code += ["external.py"]
    jobs = schedule(arm,i,r)
    if smoke:
        jobs = [jobs[0],jobs[-1]]
    with session(path,seed,code) as log, use():
        log.tags = dict(study=arm,id=i,run=r)
        log.write("task",schedule=[int(x["index"]) for x in jobs],smoke=smoke,release=REV)
        loaded,meta = source_pair(arm,i)
        log.write("loaded",metadata=meta,hw=telemetry())
        for j,row in enumerate(jobs):
            ix = int(row["index"])
            log.tags.update(index=ix,name=row["name"],seq=j)
            print(arm,i,r,ix,row["name"],flush=True)
            try:
                trial(log,arm,i,row,seed+ix,loaded)
            except Exception:
                error = traceback.format_exc(limit=12)[-4800:]
                print("FAILED",error,flush=True)
                log.write("failed",error=error)
                break
            gc.collect()
            torch.cuda.empty_cache()
            log.write("cost",hw=telemetry(),allocated=torch.cuda.max_memory_allocated())
            torch.cuda.reset_peak_memory_stats()


def execute(args):
    selected = complete_prs(args.tables,args.arm)
    if args.only:
        selected = [(a,i) for a,i in selected if i in args.only]
    assert selected
    if args.smoke:
        assert args.out.resolve() != ROOT.resolve()
    for r in args.run:
        order = selected[:]
        random.Random(117813+r).shuffle(order)
        for arm,i in order:
            dest = args.out/arm/f"{i}-{r}.jsonl.gz"
            if completed(dest):
                continue
            cmd = [sys.executable,"-u","-m","experiments.merge.context","--worker",arm,str(i),str(r),
                   "--out",str(dest)]
            t = time.monotonic()
            rc = subprocess.run(cmd+(["--smoke"] if args.smoke else [])).returncode
            print("status",arm,i,r,rc,round(time.monotonic()-t,2),flush=True)
            if rc:
                raise RuntimeError(f"Check {dest}")


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--run",type=int,nargs="+",default=[0,1,2])
    p.add_argument("--out",type=Path,default=ROOT)
    p.add_argument("--worker",nargs=3)
    p.add_argument("--only",type=int,nargs="+")
    p.add_argument("--tables",type=Path,default=DEFAULT)
    p.add_argument("--arm",nargs="+",choices=ARMS,default=ARMS)
    p.add_argument("--smoke",action="store_true")
    a = p.parse_args()
    if a.worker:
        arm,i,r = a.worker
        worker(arm,int(i),int(r),a.out,a.smoke)
    else:
        execute(a)
