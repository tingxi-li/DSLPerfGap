"""SGLang TP-local embedding benchmark and output-preserving vocabulary relabeling."""
import argparse
import ast
import gc
import hashlib
from pathlib import Path

import torch
import torch.nn.functional as F
import triton
import triton.testing

from experiments.pilot.assets import CORPUS, HASHES
from experiments.pilot.common import load_py, session, telemetry
from .build import HERE, CACHE, RESULTS
from .lineage_design import git
from .lineage_loader import extract
from .lookup import bijection, describe, MODELS
from .site_assets import language_model, model_info, text_rows

OLD = "d539bf2cdaf86a9d4ce6338205e0b951f7f741c3"
NEW = "dc0b3eb68fa9ee55233b82fbdee074a471153f62"
FILES = ("DISTRIBUTION.md", "rank_local.py", "lookup.py", "site_assets.py",
         "models.py", "lineage_design.py", "lineage_loader.py", "locked.sh")


def upstream():
    """Only the GPU-relevant path. Retain the merged benchmark's own two wrappers."""
    folder = CACHE/"rank"
    folder.mkdir(parents=True, exist_ok=True)
    assert git("sglang", "rev-parse", NEW+"^1").strip() == OLD
    hashes = {}
    def read(f, rev=NEW):
        code = git("sglang", "show", rev+":"+f)
        hashes[rev+":"+f] = hashlib.sha256(code.encode()).hexdigest()
        return code
    def load(name, code):
        path = folder/(name+".py")
        path.write_text(code)
        return load_py(name, path)

    local = "python/sglang/srt/layers/vocab_parallel_embedding.py"
    mask = extract(read(local, OLD), ast.FunctionDef, "get_masked_input_and_mask")
    assert mask == extract(read(local), ast.FunctionDef, "get_masked_input_and_mask")
    helper = load("rank_mask", """from typing import Tuple
import torch
def get_compiler_backend():
    return "inductor"
_is_npu=False
"""+mask)
    kernel = read("python/sglang/kernels/ops/embeddings/vocab_parallel_embedding.py")
    target = load("rank_embed", kernel)
    src = read("test/registered/jit/benchmark/bench_vocab_parallel_embedding.py")
    body = src[src.index("DEFAULTS ="):src.index("@triton.testing.perf_report")]
    timer = read("python/sglang/jit_kernel/benchmark/utils.py")
    assert "DEFAULT_QUANTILES = [0.5, 0.2, 0.8]" in timer
    timer_fn = extract(timer, ast.FunctionDef, "run_benchmark")
    def bench(ci):
        code = """from typing import Callable, Tuple, Sequence
import torch
import triton.testing
import torch.nn.functional as F
from rank_mask import get_masked_input_and_mask
from rank_embed import vocab_parallel_embedding
DEFAULT_QUANTILES=[0.5,0.2,0.8]
def get_benchmark_range(full, ci_range):
    return """+("ci_range" if ci else "full")+"\n"+body+timer_fn
        return load("rank_bench_"+str(ci), code)
    return helper, target, bench(False), bench(True), hashes


def grid(run, bench, ci, seed, smoke):
    configs = bench.BENCHMARK_CONFIGS
    ci = set(ci.BENCHMARK_CONFIGS)
    assert ci.issubset(configs) and len(ci) == 2
    run.write("grid", total=len(configs), ci=len(ci))
    jobs = [x for x in configs if not smoke or x in ci]
    for cfg in run.order(jobs):
        t, h, v, tp, pattern, dtype = cfg
        i = configs.index(cfg)
        torch.manual_seed(seed+i)
        run.tags.update(index=i, tokens=t, hidden=h, vocab=v, tp=tp, pattern=pattern,
                        dtype=dtype, ci=cfg in ci)
        ids = bench._make_input_ids(t, v, tp, pattern)
        weight = torch.randn((v//tp, h), device="cuda", dtype=bench._dtype_from_name(dtype))
        fns = dict(old=lambda: bench._torch_vocab_parallel_embedding(ids, weight, v),
                   new=lambda: bench._triton_vocab_parallel_embedding(ids, weight, v))
        gold = F.embedding(ids.clip(0, v//tp-1), weight)
        gold[ids >= v//tp] = 0
        for arm in run.order(fns):
            out = fns[arm]()
            run.write("check", arm=arm, passed=torch.equal(out, gold))
            costs = bench.run_benchmark(fns[arm])
            run.write("timer", arm=arm, us=list(map(float, costs)), hw=telemetry())
        fns["aa"] = fns["old"]
        graphs = run.capture(fns, "merged")
        for a, (f, y) in graphs.items():
            f()
            run.write("capture_check", arm=a, passed=torch.equal(y, gold))
        for mode in run.order(["repeat", "evict"]):
            run.bench({a: g[0] for a, g in graphs.items()}, "merged", blocks=31, prep=mode)
        print(run.tags, flush=True)
        del graphs, fns, ids, weight, gold
        gc.collect()
        torch.cuda.empty_cache()


def capture(run, helper, target, ids, vocab, rank, table):
    n = len(table)
    loc = rank*n, (rank+1)*n, 0, vocab, vocab

    def old():
        valid, mask = helper.get_masked_input_and_mask(ids, *loc)
        y = F.embedding(valid.long(), table)
        y.masked_fill_(mask.unsqueeze(-1), 0)
        return y

    return run.capture(dict(old=old, aa=old,
                            new=lambda: target.vocab_parallel_embedding(ids, table, *loc)), "rank")


def ranks(run, helper, target, groups, original, shuf, altered, tp=8):
    v, h = original.shape
    assert v % tp == 0
    ids = torch.empty_like(groups[0], device="cuda")
    ids.copy_(groups[0])
    table = original.clone()
    graphs = {}
    for rank, local in enumerate(table.chunk(tp)):
        run.tags["rank"] = rank
        graphs[rank] = capture(run, helper, target, ids, v, rank, local)
    del run.tags["rank"]
    for j, prompt in enumerate(groups):
        native = prompt.cuda()
        expected = F.embedding(native, original)
        run.tags.update(request=j)
        for pattern in run.order(["real", "relabel"]):
            run.tags.update(pattern=pattern)
            ids.copy_(native if pattern == "real" else shuf[native])
            table.copy_(original if pattern == "real" else altered)
            assert torch.equal(F.embedding(ids, table), expected)
            total = torch.zeros_like(expected)
            counts = torch.bincount((ids.view(-1)//(v//tp)), minlength=tp).tolist()
            run.write("placement", counts=counts, **describe(ids))
            for r in run.order(graphs):
                run.tags.update(rank=r, owned=counts[r])
                g = graphs[r]
                gold = expected.masked_fill((ids//(v//tp)!=r).unsqueeze(-1), 0)
                for a, (fn, y) in g.items():
                    fn()
                    run.write("check", arm=a, passed=torch.equal(y, gold))
                total.add_(g["new"][1])
                for prep in run.order(["evict", "repeat"]):
                    run.bench({a: f[0] for a, f in g.items()}, "rank", blocks=31, prep=prep)
                del run.tags["rank"], run.tags["owned"]
            run.write("combined", passed=torch.equal(total, expected))
            del run.tags["pattern"]
        del run.tags["request"]


@torch.inference_mode()
def main(args):
    seed = 1172130 + args.run*5000 + ("grid", *MODELS).index(args.mode)*1000
    torch._dynamo.config.recompile_limit = 96
    file = args.out/f"{args.mode}-{args.run}.jsonl.gz"
    with session(file, seed, [str(HERE/k) for k in FILES]) as run:
        helper, target, bench, ci, hashes = upstream()
        run.tags = dict(pr=30948, run=args.run, mode=args.mode)
        run.write("configuration", old=OLD, new=NEW, files=hashes, smoke=args.smoke)
        if args.mode == "grid":
            grid(run, bench, ci, seed, args.smoke)
        else:
            weight = language_model(args.mode, torch.float16).model.embed_tokens.weight.detach().cuda()
            shuf, changed = bijection(weight, seed)
            docs, batches = text_rows(args.mode, args.run, 1 if args.smoke else 6, 4, 2048,
                                      reserve=24, stride=24)
            run.write("corpus", meta=model_info(args.mode), documents=docs,
                      source=CORPUS, sha=HASHES["data.zip"])
            for b, n in run.order([(1, 128)] if args.smoke else [(1, 128), (1, 2048), (4, 2048)]):
                run.tags.update(batch=b, length=n, vocab=len(weight), hidden=weight.size(1), tp=8)
                print(run.tags, flush=True)
                inputs = [x[:b, :n].contiguous() for x in batches]
                ranks(run, helper, target, inputs, weight, shuf, changed)
                gc.collect()
                torch.cuda.empty_cache()
        run.write("complete", hw=telemetry())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=("grid", *MODELS), required=True)
    p.add_argument("--run", type=int, required=True)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--out", type=Path, default=RESULTS/"rank_local")
    main(p.parse_args())
