"""vLLM #16828 read, write, full dispatch and scope replication on pinned Git."""
import argparse
from functools import partial
import gc
from pathlib import Path
from unittest.mock import patch

import torch

from experiments.pilot.assets import CORPUS, HASHES, REV, digest
from experiments.pilot.common import compare, load_py, session, telemetry
from experiments.pilot.paged import TOTALS, QUERIES, WHERE, subset
from experiments.pilot.kv import LAYOUTS, run_op
from . import attention_scope as scope
from .kv_git import Git, HistoricalPages, views
from .kv_git_build import BEFORE, AFTER
from .build import RESULTS, HERE
from .site_assets import language_model, model_info, text_rows

FILES = [str(HERE/f) for f in ("kv_history.py", "kv_git.py", "kv_git_build.py", "CACHE.md",
                                "native_build.py", "lineage_loader.py", "gems_loader.py", "locked.sh")]


def slots(x, total, qs):
    page = x["key_cache"].size(1)
    parts = []
    for j, (n, q) in enumerate(zip(total, qs, strict=True)):
        pos = torch.arange(n-q, n, device="cuda")
        index = x["block_tables"][j][pos//page].long()*page + pos%page
        parts.append(index)
    vec = torch.cat(parts)
    assert len(torch.unique(vec)) == len(vec) == x["query"].size(0)
    return vec


def check_writes(git, x, mapping):
    h, d = x["key"].shape[1:]
    page = x["key_cache"].size(1)
    b = mapping//page
    p = mapping%page
    for arm in ("old", "new", "key", "value"):
        _, nk, nv = LAYOUTS[arm]
        k = (x["key_cache"] if nk else x["key_cache_paged"].permute(0,3,1,2,4))
        v = (x["value_cache"] if nv else x["value_cache_paged"].permute(0,3,1,2))
        for mat in (k, v):
            mat[b,p] = float("nan")
        git.write(x, x["key"], x["value"], arm, mapping)
        for mat, name in [(k, "key"), (v, "value")]:
            assert torch.equal(mat[b,p].reshape(-1,h,d), x[name]), arm


def compare_mixed(run, git, x, gold, total, qs):
    backing = views(git, x, init=True)
    mapping = slots(x, total, qs)
    check_writes(git, x, mapping)
    def execute(name, phase):
        arm = "old" if name == "aa" else name
        case = x
        if arm in ("force_old", "force_new"):
            assert qs == (1, 1, 1)
            case = dict(x, max_seqlen_q=2)
            arm = name[6:]
        if phase == "write":
            git.write(x, x["key"], x["value"], arm, mapping)
            return
        if phase == "combined":
            if arm in ("old", "new"):
                return git.combined(case, backing, mapping, arm)
            git.write(x, x["key"], x["value"], arm, mapping)
        return run_op(git.operators, arm, case)

    for phase in run.order(["read", "write", "combined"]):
        arms = (["old", "new", "key", "value", "aa"] if phase == "write" else [*LAYOUTS, "aa"])
        if qs == (1, 1, 1) and phase != "write":
            arms.extend(["force_old", "force_new"])
        funcs = {name: partial(execute, name, phase) for name in arms}
        grouped = run.capture(funcs, phase)
        for job, _ in grouped.values():
            job()
        for name in arms:
            if phase == "write":
                run.write("check", phase=phase, arm=name, passed=True, written=len(mapping))
            else:
                parent = "new" if name in ("new", "hybrid", "force_new") else "old"
                out = grouped[name][1]
                same = torch.equal(out, grouped[parent][1])
                score = compare(out.float(), gold)
                good = score["finite"] and score["rel_l2"] <= .005 and same
                run.write("check", phase=phase, arm=name, parent=parent, parent_exact=same,
                          reference=score, passed=good)
        for prep in run.order(["evict", "repeat"]):
            run.bench({k:v[0] for k, v in grouped.items()}, phase, blocks=31, prep=prep)
        del grouped
    print(total, qs, run.tags["heads"], flush=True)


def mixed(run, args, git, seed):
    infra = load_py("mixed_16828", WHERE/"infra.py")
    for totals in run.order(TOTALS[:1] if args.smoke else TOTALS):
        torch.manual_seed(seed + TOTALS.index(totals))
        w = infra.Workload("cross", seq_lens=list(zip(QUERIES[-1], totals, strict=True)),
                           num_query_heads=16, num_kv_heads=2, head_size=128,
                           block_size=32, num_blocks=2048, dtype="bfloat16")
        full = infra.generate_inputs(w)
        tests = [(h, q) for h in ((8,) if args.smoke else (8,16)) for q in QUERIES]
        for heads, qs in run.order(tests):
            run.tags.update(totals=totals, heads=heads, lengths=qs)
            x, ref = subset(full, qs, totals, heads)
            compare_mixed(run, git, x, ref, totals, qs)
            del x, ref
        del full


@torch.inference_mode()
def main(args):
    i = (*scope.MODELS, "mixed").index(args.model)
    seed = 781200+args.run*200+i
    file = args.out/f"{args.model}-{args.run}.jsonl.gz"
    with session(file, seed, FILES+scope.CODE) as run:
        git = Git()
        run.tags = dict(pr=16828, model=args.model, run=args.run)
        run.write("configuration", before=BEFORE, after=AFTER, hashes=git.hashes,
                  data=REV, infra=digest(WHERE/"infra.py"), smoke=args.smoke)
        if args.model == "mixed":
            mixed(run, args, git, seed)
        else:
            net = language_model(args.model, torch.float16).cuda()
            labels, x = text_rows(args.model, args.run, 1 if args.smoke else 6, 1, 2048,
                                  reserve=32, stride=8)
            run.write("documents", metadata=model_info(args.model), corpus=CORPUS,
                      documents=labels, sha=HASHES["data.zip"])
            with patch.object(scope, "Pages", partial(HistoricalPages, git=git)):
                for n, q in run.order([(512,1),(512,128)] if args.smoke else scope.CASES):
                    run.tags.update(length=n, chunk=q)
                    print(run.tags, flush=True)
                    torch.cuda.reset_peak_memory_stats()
                    scope.measure(run, net, git.operators, n, q, x)
                    gc.collect()
                    torch.cuda.empty_cache()
        run.write("done_cases", hw=telemetry())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--run", type=int, required=True)
    p.add_argument("--model", choices=(*scope.MODELS, "mixed"), required=True)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--out", type=Path, default=RESULTS/"kv_history")
    main(p.parse_args())
