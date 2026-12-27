"""Follow the SGLang #25775 benchmark's CI range versus full local coverage."""
import argparse
import ast
import gc
import hashlib
import itertools
from pathlib import Path
import random

from .build import RESULTS, HERE
from .lineage_loader import extract
from .native_build import git, records, load_one, ROOT
from .graph_nodes import node_types

PR = 25775
FILES = ["ci_router.py","CI.md","graph_nodes.py","native.csv","native_build.py",
         "lineage_loader.py","locked.sh"]


def upstream():
    row = records()[PR]
    rev = row["after"]
    hashes = {}
    def source(path, sha=rev):
        text = git("sglang", "show", sha+":"+path)
        hashes[sha+":"+path] = hashlib.sha256(text.encode()).hexdigest()
        return text
    assert git("sglang","rev-parse",rev+"^").strip() == row["before"]
    pipeline = source(".github/workflows/pr-test-sgl-kernel.yml")
    assert "SGLANG_IS_IN_CI: true" in pipeline and "timeout 60 python3" in pipeline
    assert "return envs.SGLANG_IS_IN_CI.get()" in source("python/sglang/utils.py")
    tests = source("sgl-kernel/tests/test_moe_topk_softmax.py")
    assert "512],  # num_experts" in tests
    module = "sgl-kernel/python/sgl_kernel/moe.py"
    defaults = extract(source(module), ast.FunctionDef, "topk_softmax")
    assert defaults == extract(source(module,row["before"]), ast.FunctionDef, "topk_softmax")
    assert all(s in defaults for s in ("bool = False","float = 0.0","Optional[torch.Tensor] = None"))
    path = "sgl-kernel/benchmark/bench_moe_topk_softmax.py"
    text = source(path)
    fn = extract(text, ast.FunctionDef, "sglang_topk_softmax")
    assert fn == extract(source(path, row["before"]), ast.FunctionDef, "sglang_topk_softmax")
    code = text[text.index("if IS_CI:"):text.index("# Filter providers")]
    configs = []
    for mode in (False,True):
        env = {"IS_CI":mode,"itertools":itertools}
        exec(code,env)
        configs.append(env["configs"])
    cases, ci = configs
    assert ci == [(128,32,2)] and ci[0] in cases and len(set(cases)) == len(cases) == 240
    assert "do_bench_cudagraph(fn, quantiles=quantiles)" in text
    return row, hashes, fn, cases, ci[0]


def call(wrapper, side):
    import torch
    kernel = load_one(PR,side)
    def dispatch(topk_weights, topk_ids, gating_output):
        return kernel(topk_weights, topk_ids, gating_output, False, 0., None)
    env = {"torch":torch,"topk_softmax":dispatch}
    exec(wrapper,env)
    return env["sglang_topk_softmax"]


def check(x, k, outputs):
    import torch
    p = x.softmax(-1)
    gold, ids = p.topk(k)
    vals = {}
    ok = True
    for arm,(w,i) in outputs.items():
        j = i.long()
        sorted_ids = j.sort(-1).values
        distinct = not bool((sorted_ids[:,1:] == sorted_ids[:,:-1]).any())
        valid = bool(((j>=0)&(j<x.size(1))).all())
        expected = p.gather(-1,j) if valid else torch.full_like(w,float("nan"))
        correct = (valid and distinct and torch.isfinite(w).all().item() and
                   torch.allclose(w,gold,rtol=1e-4,atol=1e-4) and
                   torch.allclose(w,expected,rtol=1e-4,atol=1e-4))
        ok = ok and correct
        vals[arm] = dict(valid=correct, oracle_id_diff=int((ids!=j).sum()),
                         error=float((w-gold).abs().max()))
    same = torch.equal(outputs["old"][1], outputs["new"][1])
    weights = torch.allclose(outputs["old"][0],outputs["new"][0],rtol=1e-4,atol=1e-4)
    return dict(valid=bool(ok and same and weights), same_ids=same, weights=weights, checks=vals)


def measure(run, fns, cfg, seed, smoke):
    import torch
    import triton.testing
    from experiments.pilot.common import telemetry
    n,d,k = cfg
    torch.manual_seed(seed)
    x = torch.randn((n,d),device="cuda",dtype=torch.float32)
    jobs = {a:lambda f=f:f(x,k) for a,f in fns.items()}
    outputs = {a:f() for a,f in jobs.items()}
    run.write("check", **check(x,k,outputs))
    for key in run.order(jobs):
        torch.cuda.synchronize()
        times = triton.testing.do_bench_cudagraph(jobs[key],quantiles=[.5,.2,.8])
        run.write("timer",arm=key,us=[float(v)*1000 for v in times],hw=telemetry())
    run.write("nodes", kinds={a:node_types(f) for a,f in jobs.items()})
    jobs["aa"] = jobs["old"]
    graphs = run.capture(jobs,"full")
    for a,(f,y) in graphs.items():
        f()
        ref = outputs["old" if a=="aa" else a]
        run.write("capture_check",arm=a,valid=all(torch.equal(z,q) for z,q in zip(ref,y,strict=True)))
    for prep in run.order(["evict","repeat"]):
        run.bench({a:g[0] for a,g in graphs.items()},"full",blocks=31,prep=prep)


def main(args):
    import torch
    from experiments.pilot.common import session
    from experiments.pilot.assets import digest
    row, hashes, fn, cases, ci = upstream()
    seed = 875001+args.run*1000
    assert not args.smoke or args.out != RESULTS/"ci_router"
    with session(args.out/f"router-{args.run}.jsonl.gz",seed,[str(HERE/f) for f in FILES]) as run:
        fns = {a:call(fn,side) for a,side in [("old","before"),("new","after")]}
        bins = {s:digest(Path((ROOT/f"nx_{PR}_{s}"/"so.txt").read_text().strip()))
                for s in ("before","after")}
        run.write("task",metadata=row,hashes=hashes,grid=len(cases),ci=ci,binaries=bins,smoke=args.smoke)
        selected = [ci]+run.order([c for c in cases if c != ci])
        if args.smoke:
            selected = [ci,(128,512,2),(4096,512,10),(512,12,8)]
        for cfg in selected:
            i = cases.index(cfg)
            run.tags = dict(index=i, run=args.run, tokens=cfg[0], experts=cfg[1], k=cfg[2], ci=cfg==ci)
            measure(run,fns,cfg,seed+i,args.smoke)
            print(i,cfg,flush=True)
            gc.collect()
            torch.cuda.empty_cache()


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--run",type=int,required=True)
    p.add_argument("--out",type=Path,default=RESULTS/"ci_router")
    p.add_argument("--smoke",action="store_true")
    main(p.parse_args())
