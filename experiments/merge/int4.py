"""Follow an isolated projection through actual grouping, dispatch and the two GEMMs."""
import argparse
from functools import partial
import gc
from pathlib import Path

import torch
import torch.nn.functional as F

from experiments.pilot.assets import digest
from experiments.pilot.common import compare, session, telemetry
from .build import HERE, RESULTS
from .cohort import load_case
from .graph_nodes import node_types
from .int4_build import identity
from .int4_design import grid, phases
from .int4_pair import Int4

FILES = ("int4.py", "int4_pair.py", "int4_build.py", "int4_design.py", "INT4.md", "moe_pair.py",
         "moe_build.py", "cohort.py", "graph_nodes.py", "locked.sh")


def dense(weights, expert):
    """Unpack only this expert. Weights are packed in K, zeros in N."""
    w, scale, zero = (x[expert] for x in weights)
    q = torch.stack((w & 15, w >> 4), dim=-1).reshape(w.size(0), scale.size(1), -1)
    z = torch.stack((zero & 15, zero >> 4), dim=1).reshape_as(scale)
    y = (q.float()-z.float()[..., None])*scale.float()[..., None]
    return y.flatten(1)


def reference(x, up, down, score, ids):
    gates = x.new_empty((*ids.size(), up[0].size(1)), dtype=torch.float32)
    outputs = x.new_empty((*ids.size(), x.size(-1)), dtype=torch.float32)
    for i in ids.unique().tolist():
        r, k = torch.where(ids == i)
        a = F.linear(x[r].float(), dense(up, i))
        gates[r, k] = a
        if down is not None:
            u, v = a.chunk(2, dim=1)
            outputs[r, k] = F.linear(F.silu(u)*v, dense(down, i))
    return gates, (outputs * score[..., None]).sum(1) if down is not None else None


def validate(y, target):
    score = compare(y.float(), target, tol=.01)
    score["passed"] = y.dtype == torch.float16 and score["finite"] and score["rel_l2"] <= .02
    return score


def time_calls(run, calls, target, phase):
    nodes = {}
    for name in run.order(calls):
        calls[name]()
        nodes[name] = node_types(calls[name])
    run.write("nodes", phase=phase, nodes=nodes)
    graphs = run.capture(calls, phase)

    def check(iteration):
        ok = []
        old = graphs["old"][1]
        for name, (_, out) in graphs.items():
            score = validate(out, target)
            paired = validate(out, old.float())
            ok.append(score["passed"] and paired["passed"])
            run.write("check", phase=phase, arm=name, iteration=iteration, fp32=score, paired=paired)
        return all(ok)

    good = True
    for i in range(10):
        for name in run.order(graphs):
            graphs[name][0]()
        good = check(str(i)) and good
    for prep in run.order(("evict", "repeat")):
        run.bench({k: v[0] for k, v in graphs.items()}, phase, blocks=31, prep=prep, prechecks=good)
        check(prep)


def one(run, row, infra, pair):
    m, h, inner, e, top = (row[k] for k in ("m", "h", "inner_width", "e", "top"))
    layers = {k: obj.layer(row) for k, obj in pair.items()}
    layer = layers["new"]
    group = layer.group_size
    assert group == layers["old"].group_size and group == (64 if inner == 64 else 128)
    assert layer.group_size_div_factor*group == 128
    assert all({n: list(p.size()) for n,p in mod.named_parameters()}
               == {n: list(p.size()) for n,p in layer.named_parameters()} for mod in layers.values())
    metadata = {k: obj.details(row, layer, group) for k, obj in pair.items()}
    can_run = metadata["new"]["down"]["divides"]
    assert can_run == (inner != 64)
    run.write("weights", group=group, configs=metadata, can_run_module=can_run,
              dims={n: list(p.size()) for n,p in layer.named_parameters()})
    x = torch.randn((m, h), dtype=torch.float16, device="cuda")/10
    make = infra._make_int4_expert_weights
    up = make(e, 2*inner, h, 128, True, torch.float16, "cuda")
    down = make(e, h, inner, group, True, torch.float16, "cuda") if can_run else None
    logits = torch.randn((m, e), dtype=x.dtype, device=x.device)
    score, ids = logits.float().softmax(-1).topk(top)
    ids = ids.int().contiguous()
    original, outputs = reference(x, up, down, score, ids)
    adjusted = up
    if group == 64:
        adjusted = (up[0], *(q.repeat_interleave(2, dim=-1) for q in up[1:]))
        equal = all(torch.equal(dense(up,i), dense(adjusted,i)) for i in range(e))
        run.write("divisor", same_weights=equal)
        assert equal
    for pack, prefix in ((adjusted, "w13"), (down, "w2")):
        if pack is not None:
            for tensor, suffix in zip(pack, ("qweight", "scales", "qzeros"), strict=True):
                p = getattr(layer, prefix+"_"+suffix)
                assert tensor.shape == p.shape and tensor.dtype == p.dtype

    for phase in run.order(phases(row)):
        calls, slots = {}, []
        for arm in ("old", "new", "aa"):
            p = pair["old" if arm == "aa" else arm]
            if phase == "module":
                calls[arm] = partial(p.module, x, adjusted, down, group, score, ids)
            else:
                w, g = (up, 128) if phase == "released" else (adjusted, group)
                fn, slot = p.up(x, w, g, score, ids, layer.w2_qweight.size())
                slot.fill_(.5)
                slots.append(slot)
                calls[arm] = fn
        time_calls(run, calls, outputs if phase == "module" else original, phase)
        del calls, slots


@torch.inference_mode()
def main(args):
    _, infra, _, _ = load_case(106)
    with session(args.out/f"grid-{args.run}.jsonl.gz", 3910621+args.run,
                 [str(HERE/k) for k in FILES]) as run:
        run.tags = dict(pr=13321, run=args.run)
        run.write("config", versions=identity(), smoke=args.smoke, infra=digest(Path(infra.__file__)))
        pair = {arm: Int4(arm) for arm in ("old", "new")}
        rows = grid()
        if args.smoke:
            rows = [rows[i] for i in (0, 2, 5, 20)]
        for row in run.order(rows):
            run.tags.update(row)
            print(run.tags, flush=True)
            one(run, row, infra, pair)
            gc.collect()
            torch.cuda.empty_cache()
        run.write("complete", hw=telemetry())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--run", type=int, required=True)
    p.add_argument("--out", type=Path, default=RESULTS/"int4")
    p.add_argument("--smoke", action="store_true")
    main(p.parse_args())
