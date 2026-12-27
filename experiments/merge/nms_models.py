"""Measure each historical batched NMS at actual detector call sites and in complete forwards."""
from argparse import ArgumentParser
from functools import partial
from pathlib import Path
from unittest.mock import patch

import torch
import torchvision
from torchvision.ops import boxes as box_ops

from experiments.pilot.common import session, telemetry
from .build import HERE, RESULTS
from .nms_assets import MODELS, TWO_STAGE, initialize, tensor
from .nms_build import libraries
from .nms_cases import (
    DEFAULTS, LOCAL, FULL, full_arms, local_arms, requests, seed, setting, sites)
from .nms_design import implementation
from .nms_runtime import (
    bind, fingerprint, index_result, input_record, peak, table, trace, wall)

PROTOCOL = ("NMS.md", "NMS_MODELS.md", "nms_revisions.csv", "nms_public.csv",
            "nms_source.py", "nms_build.py", "nms_assets.csv", "nms_images.csv",
            "nms_assets.py", "nms_design.py", "nms_cases.py", "nms_runtime.py", "nms_models.py")
STOCK = box_ops.batched_nms


def get(model, net):
    if model in TWO_STAGE:
        return net.roi_heads.score_thresh, net.rpn.pre_nms_top_n()
    return net.score_thresh, net.topk_candidates


def configure(model, net, config):
    threshold, cap = setting(model, config)
    if model in TWO_STAGE:
        net.roi_heads.score_thresh = threshold
        net.rpn._pre_nms_top_n["testing"] = cap
    else:
        net.score_thresh = threshold
        net.topk_candidates = cap
    assert get(model, net) == (threshold, cap)
    return dict(threshold=threshold, cap=cap)


class BySite:
    """Keep dispatch overhead the same in every arm. No tensor inspection in timed regions."""
    def __init__(self, arms):
        self.arms = arms
        self.calls = None
        self.i = 0
        self.total = 0

    def set(self, label):
        if self.calls is not None:
            assert self.i == len(self.calls), (self.i, len(self.calls))
            self.total += self.i
        self.calls = self.arms[label]
        self.i = 0

    def __call__(self, boxes, scores, idxs, iou_threshold):
        f = self.calls[self.i]
        self.i += 1
        return f(boxes, scores, idxs, iou_threshold)

    def finish(self):
        assert self.i == len(self.calls)
        return self.total + self.i


def forward_with_trace(fn, arms):
    calls = []
    def callback(boxes, scores, idxs, iou_threshold):
        args = (boxes, scores, idxs, iou_threshold)
        y = arms[len(calls)](*args)
        calls.append((args, y))
        return y
    with patch.object(box_ops, "batched_nms", callback):
        out, = fn()
    assert len(calls) == len(arms)
    return out, calls


def equal(a, b):
    return a.shape == b.shape and a.dtype == b.dtype and torch.equal(a, b)


def inspect_output(fn, arms, reference, source):
    out, calls = forward_with_trace(fn, arms)
    assert set(out) == set(reference)
    fields = {name: equal(out[name], expected) for name,expected in reference.items()}
    results = []
    for (args, y), (orig, old) in zip(calls, source, strict=True):
        same = args[3] == orig[3] and all(equal(x, t) for x, t in zip(args[:3], orig[:3], strict=True))
        results.append(dict(inputs=same, exact=equal(y, old), kept=len(y), boxes=len(args[0]),
                            same_set=equal(y.sort().values, old.sort().values)))
    final = all(fields.values())
    return dict(exact=final and all(t["inputs"] and t["exact"] for t in results), sites=results,
                final=final, fields=fields, detections=len(out["boxes"]))


def local(run, pos, args, output, tables, funcs, smoke):
    expected = output.cpu().numpy()
    info = input_record(args, expected)
    paths = {k: trace(k, args, tables, expected) for k in funcs
             if k != "stock" and k == implementation(k)}
    run.write("site", phase=pos, info=info, paths=paths, hw=telemetry())
    scope = bind(funcs, args)
    def check(moment):
        values = {k: index_result(scope[k](), expected) for k in run.order(scope)}
        run.write("check", phase=pos, moment=moment, checks=values,
                  valid=all(x["exact"] for x in values.values()))
    check("before")
    memory = {k: peak(scope[k]) for k in run.order(scope)}
    run.write("memory", phase=pos, peak={k: p[0] for k,p in memory.items()},
              allocated=max(p[1] for p in memory.values()), hw=telemetry())
    wall(run, scope, pos, 3 if smoke else LOCAL, 1 if smoke else 3)
    check("after")
    assert input_record(args, expected) == info


def full(run, fn, plans, reference, source, smoke):
    def check(moment):
        checks = {k: inspect_output(fn, plans[k], reference, source) for k in run.order(plans)}
        run.write("check", phase="full", moment=moment, checks=checks,
                  valid=all(t["exact"] for t in checks.values()))
    check("before")
    callback = BySite(plans)
    blocks, warm = (3, 1) if smoke else (FULL, 2)
    with patch.object(box_ops, "batched_nms", callback):
        memory = {}
        for k in run.order(plans):
            callback.set(k)
            memory[k] = peak(fn)
        run.write("memory", phase="full", peak={k: p[0] for k,p in memory.items()},
                  allocated=max(p[1] for p in memory.values()), hw=telemetry())
        wall(run, dict.fromkeys(plans, fn), "full", blocks, warm, prepare=callback.set)
    count = callback.finish()
    assert count == len(plans) * (1+blocks+warm) * len(source)
    run.write("bindings", total=count, hw=telemetry())
    check("after")


def measure(run, model, cfg, data, net, x, tables, smoke):
    positions = sites(model)
    params = configure(model, net, cfg)
    fn = partial(net, [x])
    reference, source = forward_with_trace(fn, [STOCK]*len(positions))
    fields = {k: list(v.shape) for k, v in reference.items()}
    assert all(torch.isfinite(y).all().item() for y in reference.values())
    assert {"labels", "scores", "boxes"} <= set(reference)
    run.write("input", params=params, image=data, shape=list(x.shape),
              tensor=fingerprint(x.cpu().numpy()), output=fields, hw=telemetry())
    funcs = table(tables, [k for k in local_arms() if k != "stock"])
    funcs["stock"] = STOCK
    for i in run.order(range(len(positions))):
        args, keep = source[i]
        local(run, positions[i], args, keep, tables, funcs, smoke)
    plans = {k: tuple(funcs[t] for t in v) for k,v in full_arms(model).items()}
    full(run, fn, plans, reference, source, smoke)
    assert box_ops.batched_nms is STOCK
    run.write("end_input", hw=telemetry())


def main(args):
    out = args.out or RESULTS/"nms_models"
    if args.smoke and out.resolve() == (RESULTS/"nms_models").resolve():
        raise ValueError("Choose a separate --out for preflight")
    model, r = args.model, args.run
    tables, builds = libraries()
    net, transform = initialize(model)
    assert not net.training and get(model, net) == DEFAULTS[model]
    cases = requests(model, r, args.smoke)
    with torch.inference_mode(), session(out/f"{model}-{r}.jsonl.gz", seed(model, r),
                                        [HERE/k for k in PROTOCOL]) as run:
        run.tags = dict(model=model, run=r, smoke=args.smoke)
        net.cuda()
        run.write("libs", builds=builds, torchvision=torchvision.__version__)
        for j,(v,config) in enumerate(cases):
            run.tags.update(slot=int(v["slot"]), config=config)
            measure(run, model, config, v, net, tensor(v, transform).cuda(), tables, args.smoke)
            print(model, r, j+1, "/", len(cases), v["image_id"], config, flush=True)
        del run.tags["slot"], run.tags["config"]
        print("Complete", model, r, len(cases), flush=True)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--model", choices=MODELS, required=True)
    cli.add_argument("--run", type=int, choices=range(3), required=True)
    cli.add_argument("--out", type=Path)
    cli.add_argument("--smoke", action="store_true")
    main(cli.parse_args())
