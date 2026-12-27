"""One preregistered NMS panel per process. See NMS.md before running."""
from argparse import ArgumentParser
from dataclasses import asdict
from functools import partial
from pathlib import Path

import torch
import torchvision

from experiments.pilot.common import session, telemetry
from .build import HERE, RESULTS
from .nms_build import libraries
from .nms_design import (
    PANELS, REPEATS, LAUNCHES, SENTINEL, THRESHOLD, expected_mask, implementation,
    input_seed, inputs, labels, make_cpu, preflight, public_pair, seed, stages)
from .nms_parts import library
from .nms_runtime import (
    bind, history, index_result, input_record, peak, stock, table, trace, wall)

PROTOCOL = ("NMS.md", "nms_revisions.csv", "nms_public.csv", "nms_source.py", "nms_build.py",
            "nms_parts.py", "nms_design.py", "nms_runtime.py", "nms_bench.py")


def prepare(x, run):
    boxes, scores, idx, expected = make_cpu(x, run)
    args = [boxes.cuda(), scores.cuda()]
    if x.classes:
        args.append(idx.cuda())
    args.append(THRESHOLD)
    return tuple(args), expected


def measure(run, funcs, phase, validate, smoke):
    def check(moment):
        checks = {k: validate(k, funcs[k]) for k in run.order(funcs)}
        run.write("check", phase=phase, moment=moment, checks=checks,
                  valid=all(v["exact"] for v in checks.values()))
    check("before")
    usage = {k: peak(funcs[k]) for k in run.order(funcs)}
    run.write("memory", phase=phase, peak={k: v[0] for k,v in usage.items()},
              allocated=max(v[1] for v in usage.values()), hw=telemetry())
    blocks, warm = (3, 1) if smoke else (REPEATS, 3)
    if phase == "mask":
        run.bench(funcs, phase, blocks=blocks, inner=(2 if smoke else LAUNCHES), warm=warm)
    else:
        wall(run, funcs, phase, blocks, warm)
    check("after")


def ordinary(run, x, args, expected, plan, parts, smoke):
    _, order = args[1].sort(descending=True, stable=True)
    dets = args[0].index_select(0, order)
    mask = torch.empty((x.n, (x.n+63)//64), dtype=torch.int64, device="cuda")
    refs = {flag: torch.from_numpy(expected_mask(x, order.cpu().numpy(), flag)).cuda()
            for flag in (False, True)}

    def fill(k):
        return partial(getattr(parts, implementation(k)), dets, mask, THRESHOLD)

    def test(k, f):
        skip = implementation(k) in ("skip", "skip_mul", "common")
        mask.fill_(SENTINEL)
        f()
        return dict(exact=torch.equal(mask, refs[skip]), skipped=skip, words=mask.numel())

    measure(run, {k: fill(k) for k in labels(plan["mask"])}, "mask", test, smoke)
    check = test("common", fill("common"))
    assert check["exact"], check
    run.write("shared", **check, hw=telemetry())
    del refs
    funcs = {k: partial(getattr(parts, implementation(k)), args[0], order, mask)
             for k in labels(plan["suffix"])}
    measure(run, funcs, "suffix", lambda k, f: index_result(f(), expected), smoke)


def case(run, x, r, tables, parts, smoke):
    args, expected = prepare(x, r)
    plan = stages(x)
    phase = "batch" if x.classes else "one"
    names = labels(plan[phase])
    funcs = bind(table(tables, names), args)
    desc = input_record(args, expected)
    reference = index_result(stock(args), expected)
    paths = {k: trace(k, args, tables, expected) for k in names if k == implementation(k)}
    run.write("input", case=asdict(x), input_seed=input_seed(x, r), info=desc,
              reference=reference, paths=paths, hw=telemetry())
    if x.panel == "public":
        history(run, funcs, public_pair(x), smoke)
    measure(run, funcs, phase, lambda k, f: index_result(f(), expected), smoke)
    if x.panel == "ordinary":
        ordinary(run, x, args, expected, plan, parts, smoke)
    assert input_record(args, expected) == desc
    assert index_result(stock(args), expected) == reference
    run.write("end_input", hw=telemetry())


def main(args):
    out = args.out or RESULTS/"nms_bench"
    if args.smoke and out.resolve() == (RESULTS/"nms_bench").resolve():
        raise ValueError("Choose a separate --out directory for smoke tests")
    panel, r = args.panel, args.run
    cases = [x for x in inputs(panel) if not args.smoke or preflight(x)]
    tables, builds = libraries()
    parts, fragments = library()
    with torch.inference_mode(), session(out/f"{panel}-{r}.jsonl.gz", seed(panel, 3 if args.smoke else r),
                                        [HERE/f for f in PROTOCOL]) as run:
        run.tags = dict(smoke=args.smoke, panel=panel, run=r)
        run.write("libs", builds=builds, fragments=fragments, torchvision=torchvision.__version__)
        for j, x in enumerate(run.order(cases)):
            run.tags["key"] = x.key
            case(run, x, 3 if args.smoke else r, tables, parts, args.smoke)
            print(panel, r, j+1, "/", len(cases), x.key, flush=True)
        del run.tags["key"]
        print("Complete", panel, r, len(cases), flush=True)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--panel", choices=PANELS, required=True)
    p.add_argument("--run", type=int, choices=range(3), required=True)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--out", type=Path)
    main(p.parse_args())
