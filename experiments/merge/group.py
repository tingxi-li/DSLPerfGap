"""Bridge Liger's published forward grid and test launch/specialization mechanisms."""
import argparse
import csv
import gc
import hashlib
import io
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from types import FunctionType, ModuleType

import torch
import triton
import triton.testing

from experiments.pilot.common import load_py, session, telemetry, compare
from experiments.pilot.assets import digest
from .build import HERE, RESULTS, CACHE

REPO = Path(os.environ.get("MERGE_DATA", "/tmp/merge_study"))/"Liger-Kernel"
OLD = "5057ca8799f2ad2d7e36a1c1440a68f4f037f27b"
NEW = "dea3a772e18bb2610341f7bd9e7ecb1284bec023"
FILES = ("GROUP.md", "group.py", "locked.sh")
FOLDER = CACHE/"liger"/"1112"
EPS = 1e-6
WIDTHS = (4096, 8192, 16384, 32768)
CPG = (1, 2, 4, 8, 16)


def git(sha, path):
    return subprocess.check_output(["git", "-C", REPO, "show", sha+":"+path])


def grid(sha):
    raw = git(sha, "benchmark/data/all_benchmark_data.csv").decode()
    cases = []
    for r in csv.DictReader(io.StringIO(raw)):
        if (r["kernel_name"], r["kernel_provider"], r["kernel_operation_mode"],
                r["metric_name"]) == ("group_norm", "liger", "forward", "speed"):
            params = json.loads(r["extra_benchmark_config_str"])
            assert (params["M"], params["H"], params["channels_per_group"], params["eps"],
                    params["dtype"]) == (128, 512, 4, EPS, "torch.float32")
            cases.append((int(r["x_value"]), r["gpu_name"]))
    assert sorted(c for c, _ in cases) == [32*2**i for i in range(7)], cases
    return sorted(cases)


def module(name, path):
    m = ModuleType(name)
    m.__path__ = [str(path)]
    sys.modules[name] = m
    return m


def load_api():
    FOLDER.mkdir(parents=True, exist_ok=True)
    files = ("utils.py", "ops/utils.py", "ops/group_norm.py", "transformers/group_norm.py")
    classes, functions, hashes = {}, {}, {}
    assert subprocess.check_output(["git", "-C", REPO, "rev-parse", NEW+"^1"]).decode().strip() == OLD
    for f in files:
        if f != "ops/group_norm.py":
            assert git(OLD, "src/liger_kernel/"+f) == git(NEW, "src/liger_kernel/"+f)
    for arm, sha in [("old", OLD), ("new", NEW)]:
        folder = FOLDER/sha
        for f in files:
            path = folder/f
            path.parent.mkdir(exist_ok=True, parents=True)
            path.write_bytes(git(sha, "src/liger_kernel/"+f))
        hashes[arm] = {f: digest(folder/f) for f in files}
        module("liger_kernel", folder)
        ops = module("liger_kernel.ops", folder/"ops")
        gn = load_py("ops_group_"+arm, folder/"ops/group_norm.py")
        functions[arm] = gn.group_norm_forward
        ops.LigerGroupNormFunction = gn.LigerGroupNormFunction
        classes[arm] = load_py("gn_api_"+arm, folder/"transformers/group_norm.py").LigerGroupNorm
    return functions, classes, hashes


def specialize(key, span=None):
    text = (FOLDER/NEW/"ops/group_norm.py").read_text()
    if key == "divisor":
        assert span is not None
        term = "hidden_size_per_channel = hidden_size // channels_per_group"
        assert text.count(term) == 1
        text = text.replace(term, f"hidden_size_per_channel = {span}")
        key += str(span)
    else:
        assert key in ("size", "channels", "both")
        for kind, name in [("size", "hidden_size"), ("channels", "channels_per_group")]:
            if key in (kind, "both"):
                src = f"    {name},  #"
                assert text.count(src) == 1
                text = text.replace(src, f"    {name}: tl.constexpr,  #")
    path = FOLDER/("static_"+key+".py")
    path.write_text(text)
    return load_py("gn_"+key, path).group_norm_forward


class Observe:
    def __init__(self, kernel, force):
        self.kernel, self.force, self.meta = kernel, force, None

    def __getitem__(self, shape):
        def call(*args, **kw):
            if self.force:
                kw["BLOCK_SIZE"] = self.force
            jit = self.kernel[shape](*args, **kw)
            if self.meta is None:
                ptx = jit.asm["ptx"]
                self.meta = dict(block=kw["BLOCK_SIZE"], warps=jit.metadata.num_warps,
                                 registers=jit.n_regs, spills=jit.n_spills, shared=jit.metadata.shared,
                                 div=len(re.findall(r"\bdiv\.(?:u|s)32", ptx)),
                                 ptx_size=len(ptx), cubin=hashlib.sha256(jit.asm["cubin"]).hexdigest())
            return jit
        return call


def instrument(fn, force=None):
    env = fn.__globals__.copy()
    key = "_group_norm_forward_kernel"
    env[key] = obs = Observe(env[key], force)
    return FunctionType(fn.__code__, env), obs


def check(run, arm, out, old, gold, obs=None):
    if not isinstance(out, tuple):
        out, old, gold = (out,), (old,), (gold,)
    a = [compare(u, v, 1e-4) for u, v in zip(out, old, strict=True)]
    b = [compare(u, v, 1e-4) for u, v in zip(out, gold, strict=True)]
    run.write("check", arm=arm, pair=a, reference=b, launch=obs.meta if obs else None,
              exact=all(g["exact"] for g in a), passed=all(g["strict"] for g in a+b))


def original(run, classes, cases, seed, smoke):
    for c, _ in run.order(cases[:1] if smoke else cases):
        run.tags.update(channels=c, per_group=4, length=512, batch=128)
        torch.manual_seed(seed+c)
        x = torch.randn(128, c, 512, device="cuda")
        gold = torch.nn.functional.group_norm(x, c//4, eps=EPS)
        m = {a: ctor(c, c//4, eps=EPS).eval().cuda() for a, ctor in classes.items()}
        calls = {arm: lambda fn=fn: fn(x) for arm, fn in m.items()}
        for a in run.order(calls):
            ms = triton.testing.do_bench(calls[a], rep=500, quantiles=[.5, .2, .8])
            run.write("timer", arm=a, ms=list(map(float, ms)))
        calls["aa"] = calls["old"]
        graphs = run.capture(calls, "public")
        for a, (f, y) in graphs.items():
            f()
            check(run, a, y, graphs["old"][1], gold)
        for prep in run.order(["repeat", "evict"]):
            run.bench({k: g[0] for k, g in graphs.items()}, "public", blocks=31, prep=prep)
        print("public", c, flush=True)
        del graphs, gold, x, m, calls
        gc.collect()
        torch.cuda.empty_cache()


def factorial(run, fns, seed, smoke):
    fixed = {a: specialize(a) for a in ("size", "channels", "both")}
    cases = [(w, cpg) for w in WIDTHS for cpg in CPG]
    for boundary, cpg in run.order([(16384, 4)] if smoke else cases):
        groups, b = 12, 16
        c = groups*cpg
        torch.manual_seed(seed+boundary+cpg)
        x0 = torch.randn(b, c, boundary//cpg+1, device="cuda")
        weight, bias = [torch.randn(c, device="cuda") for _ in range(2)]
        for shift in run.order([-1, 0, 1]):
            h = boundary//cpg+shift
            run.tags.update(channels=c, per_group=cpg, length=h, batch=b,
                            boundary=boundary, shift=shift, width=cpg*h)
            x = x0[:, :, :h].contiguous()
            gold = torch.ops.aten.native_group_norm(x, weight, bias, b, c, h, groups, EPS)
            inputs = (x, c, groups, weight, bias, EPS)
            observed = {k: instrument(fn) for k, fn in {**fns, **fixed, "aa": fns["old"],
                        "divisor": specialize("divisor", h)}.items()}
            for k, fn in fns.items():
                for tile, value in (("small", boundary), ("large", 2*boundary)):
                    observed[k+"_"+tile] = instrument(fn, value)

            def job(fn):
                y, _, mu, inv, _ = fn(*inputs)
                return y, mu, inv
            funcs = {a: lambda f=f: job(f) for a, (f, _) in observed.items()}
            graphs = run.capture(funcs, "boundary")
            assert torch.equal(x, x0[:, :, :h])
            for a, (replay, y) in graphs.items():
                replay()
                check(run, a, y, graphs["old"][1], gold, observed[a][1])
            for prep in run.order(["repeat", "evict"]):
                run.bench({k: g[0] for k, g in graphs.items()}, "boundary", blocks=31, prep=prep)
            print("boundary", boundary, cpg, shift, flush=True)
            del graphs, observed, funcs, x, gold
            gc.collect()
            torch.cuda.empty_cache()


@torch.inference_mode()
def main(args):
    seed = 879401+100000*args.run
    file = args.out/f"group-{args.run}.jsonl.gz"
    with session(file, seed, [str(HERE/f) for f in FILES]) as run:
        fns, classes, hashes = load_api()
        before, after = grid(OLD), grid(NEW)
        run.tags = dict(pr=1112, run=args.run)
        run.write("configuration", smoke=args.smoke, before=OLD, after=NEW,
                  historical=[before, after], hashes=hashes, eps=EPS)
        original(run, classes, after, seed, args.smoke)
        factorial(run, fns, seed, args.smoke)
        run.write("complete", hw=telemetry())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=RESULTS/"group")
    p.add_argument("--run", type=int, required=True)
    p.add_argument("--smoke", action="store_true")
    main(p.parse_args())
