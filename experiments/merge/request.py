"""Cumulative latency, with a growing KV cache, in a complete decoder."""
import argparse
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
import gc
import math
import time

import torch

from experiments.pilot.assets import CORPUS, HASHES
from experiments.pilot.common import session, sync_time, telemetry
from . import attention_scope as scope
from .build import HERE, RESULTS
from .kv_history import FILES as HISTORY
from .kv_git import Git, HistoricalPages
from .site_assets import language_model, model_info, text_rows

FILES = HISTORY + scope.CODE + [str(HERE/x) for x in ("REQUEST.md", "request.py")]
ARMS = ("old", "aa", "new")
STEPS = (0, 1, 2, 4, 8, 16, 32)
PROMPTS = (512, 2048)
VERSION = {"old": "old", "aa": "old", "new": "new"}
EAGER = ("tiny", "q25_3")


def native(net, ids, prompt, greedy=False):
    out = net(input_ids=ids[:, :prompt], use_cache=True, logits_to_keep=1)
    values = [out.logits]
    for j in range(STEPS[-1]):
        token = values[-1].argmax(-1) if greedy else ids[:, prompt+j:prompt+j+1]
        out = net(input_ids=token, past_key_values=out.past_key_values,
                  use_cache=True, logits_to_keep=1)
        values.append(out.logits)
    return torch.cat(values, dim=1).squeeze(0)


def comparison(x, y, greedy):
    assert x.shape == y.shape and x.ndim == 2 and len(x) == STEPS[-1]+1
    same = x.argmax(-1) == y.argmax(-1)
    diff = (~same).nonzero()
    at = len(x) if not len(diff) else int(diff[0, 0])
    limit = min(at+1, len(x)) if greedy else len(x)
    a, b = x[:limit].float(), y[:limit].float()
    rel = torch.linalg.vector_norm(a-b, dim=-1)/torch.linalg.vector_norm(b, dim=-1).clamp_min(1e-30)
    good = bool(torch.isfinite(x).all() and torch.isfinite(y).all() and torch.isfinite(rel).all())
    return dict(positions=limit, max_l2=float(rel.max()) if good else None, finite=good,
                same_top1=int(same.sum()), first_difference=at, exact=torch.equal(x, y),
                strict=bool(((a-b).abs() <= .001*(1+b.abs())).all()),
                ok=bool(good and rel.max() <= .005))


@dataclass
class Stage:
    query: int
    limit: int
    ids: torch.Tensor
    position: torch.Tensor
    query_offsets: torch.Tensor
    lengths: torch.Tensor
    mask: torch.Tensor


def stage(n, limit):
    positions = torch.arange(limit-n, limit, device="cuda")
    mask = (torch.arange(limit, device="cuda")[None] <= positions[:, None])[None, None]
    return Stage(n, limit, torch.zeros((1, n), device="cuda", dtype=torch.long), positions,
                 torch.tensor([0, n], device="cuda", dtype=torch.int32),
                 torch.tensor([limit], device="cuda", dtype=torch.int32), mask)


class Request:
    def __init__(self, net, git, size):
        self.net, self.git, self.size = net, git, size
        capacity = size+STEPS[-1]
        self.pages = HistoricalPages(net, capacity, size, git=git)
        self.prompt, self.step = stage(size, size), stage(1, capacity)
        self.plans = {arm: [VERSION[arm]]*self.pages.n for arm in ARMS}
        self.buffers = {}
        self.clear(0)
        self.update_position(1)

    def clear(self, fill):
        for layer in self.pages.backing:
            for x in layer.values():
                x.fill_(fill)

    def update_position(self, j):
        self.step.position.fill_(self.size+j-1)
        self.step.lengths.fill_(self.size+j)

    def eager(self, arm, job):
        cache = self.pages
        cache.chunk = job.query
        cache.slots = job.position
        cache.args.update(cu_seqlens_q=job.query_offsets, seqused_k=job.lengths,
                          max_seqlen_q=job.query, max_seqlen_k=job.limit)
        return scope.forward(self.net, job.ids, job.position, job.mask,
                             cache, self.git.operators, self.plans[arm])

    def capture(self, run):
        for name, job in (("prompt", self.prompt), ("step", self.step)):
            self.buffers[name] = run.capture(
                {arm: lambda a=arm: self.eager(a, job) for arm in ARMS}, name, warm=2)

    def forward(self, arm, which, eager):
        if eager:
            return self.eager(arm, getattr(self, which))
        replay, result = self.buffers[which][arm]
        replay()
        return result

    def loop(self, arm, ids, greedy=False, eager=False, markers=None, collect=False):
        # ids and the next positions stay on device. A graph launch hard-codes
        # shapes and strides only. Slots, lengths and input values all change.
        values = []
        self.prompt.ids.copy_(ids[:, :self.size])
        y = self.forward(arm, "prompt", eager)
        largest = y.argmax(-1)
        if collect:
            values.append(y.clone())
        if markers:
            markers[0].record()
        for j in range(1, STEPS[-1]+1):
            p = self.size+j-1
            self.update_position(j)
            self.step.ids.copy_(largest if greedy else ids[:, p:p+1])
            y = self.forward(arm, "step", eager)
            largest = y.argmax(-1)
            if collect:
                values.append(y.clone())
            if markers and j in markers:
                markers[j].record()
        if collect:
            return torch.cat(values, dim=1).squeeze(0)


def validate(run, job, ids, reference, mode):
    generated = mode == "greedy"
    outputs = {}
    for arm in ARMS:
        job.clear(.125 if arm == "aa" else 0.)
        outputs[arm] = job.loop(arm, ids, greedy=generated, eager=mode == "eager", collect=True)
    for arm, output in outputs.items():
        stock = comparison(output, reference, generated)
        pair = comparison(output, outputs["old"], generated)
        valid = stock["ok"] and (arm != "aa" or pair["exact"])
        run.write("check", arm=arm, reference=stock, pair=pair, passed=valid)


def measure(run, job, ids, mode, blocks):
    events = {j: torch.cuda.Event(enable_timing=True) for j in STEPS}
    start = torch.cuda.Event(enable_timing=True)
    schedule = [run.order(ARMS) for _ in range(blocks)]
    times = defaultdict(lambda: {a: [] for a in ARMS})
    for event in (start, *events.values()):
        event.record()
    t0 = sync_time()
    for order in schedule:
        for arm in order:
            tick = time.perf_counter()
            start.record()
            job.loop(arm, ids, greedy=mode == "greedy", eager=mode == "eager", markers=events)
            wall = (sync_time()-tick)*1e6
            times["wall"][arm].append(wall)
            for j, end in events.items():
                elapsed = 1000*start.elapsed_time(end)
                assert math.isfinite(elapsed) and elapsed > 0
                times[f"through{j}"][arm].append(elapsed)
            times["decode"][arm].append(1000*events[0].elapsed_time(events[STEPS[-1]]))
    duration = sync_time()-t0
    for phase, samples in times.items():
        run.write("time", samples=samples, order=schedule, phase=phase, wall_s=duration,
                  hw=telemetry())


@torch.inference_mode()
def main(args):
    seed = 640811 + args.run*100 + scope.MODELS.index(args.model)
    path = args.out/f"{args.model}-{args.run}.jsonl.gz"
    with session(path, seed, FILES) as run:
        net = language_model(args.model, torch.float16).cuda()
        git = Git()
        labels, docs = text_rows(args.model, args.run, 1 if args.smoke else 6, 1, 2080,
                                  reserve=56, stride=8)
        run.tags = dict(pr=16828, model=args.model, run=args.run)
        run.write("configuration", metadata=model_info(args.model), corpus=CORPUS, sha=HASHES["data.zip"],
                  documents=labels, hashes=git.hashes, smoke=args.smoke)
        for size in run.order(PROMPTS):
            run.tags.update(prompt=size)
            print("BEGIN", run.tags, flush=True)
            job = Request(net, git, size)
            job.prompt.ids.copy_(docs[0][:, :size])
            job.capture(run)
            modes = ["matched", "greedy"] + (["eager"] if args.model in EAGER else [])
            for j, doc in enumerate(docs):
                ids = doc.cuda()
                matched = native(net, ids, size)
                greedy = native(net, ids, size, greedy=True)
                for mode in run.order(modes):
                    run.tags.update(request=j, mode=mode)
                    validate(run, job, ids, greedy if mode == "greedy" else matched, mode)
                    measure(run, job, ids, mode, 2 if args.smoke else 7)
                    print("done", run.tags, flush=True)
                del run.tags["request"], run.tags["mode"]
            run.write("complete", hw=telemetry())
            del job
            gc.collect()
            torch.cuda.empty_cache()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=scope.MODELS, required=True)
    p.add_argument("--run", type=int, choices=(0, 1, 2), required=True)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--out", type=Path, default=RESULTS/"request")
    main(p.parse_args())
