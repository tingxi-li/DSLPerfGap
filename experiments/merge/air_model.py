"""FlashInfer #2752 after the final projection in captured cached model steps."""
import argparse
import gc
from pathlib import Path

import torch
import tvm_ffi

from experiments.pilot.common import compare, session, sync_time, telemetry
from experiments.pilot.assets import CORPUS, HASHES
from .air import Air, VERSIONS, FILES as AIR_FILES, fidelity, oracle
from .build import HERE, RESULTS
from .decode_step import Step, select
from .site_assets import language_model, model_info

FILES = AIR_FILES + ("air_model.py", "decode_step.py", "site_assets.py", "models.py")
BATCHES = (1, 16, 99, 128)
POINTS = (.5, .8, 1.)
ARMS = ("old", "new", "aa")


def measure(run, model, air, requests, smoke):
    step = Step(model, requests[0])
    sample = step().squeeze(1)
    logits = torch.empty_like(sample)
    probs = torch.empty_like(sample, dtype=torch.float32)
    b, v = probs.shape
    run.write("model_meta", batch=b, vocab=v, blocks_row=air.blocks(b, v),
              prefix=step.length-1, output_dtype=str(sample.dtype))
    logits.copy_(sample)
    probs.copy_(logits.float().softmax(-1))
    del sample
    def run_phase(phase, arm, p):
        if phase == "op":
            return air.apply(arm, probs, p)
        if phase == "post":
            return air.apply(arm, logits.float().softmax(-1), p)
        out = step().squeeze(1)
        return out, air.apply(arm, out.float().softmax(-1), p)

    graphs = {}
    points = [.5] if smoke else POINTS
    for p in run.order(points):
        run.tags.update(p=p)
        for phase in ("op", "post", "full"):
            calls = {arm: lambda a=arm: run_phase(phase, a, p) for arm in ARMS}
            graphs[p, phase] = run.capture(calls, phase)
    del run.tags["p"]
    for i, batch in enumerate(requests):
        t0 = sync_time()
        dynamic = step.update(batch).squeeze(1)
        logits.copy_(step().squeeze(1))
        probs.copy_(logits.float().softmax(-1))
        err = compare(logits, dynamic)
        run.write("replay", request=i, collect_s=sync_time()-t0, dynamic=err,
                  predictions=b, same_top1=int((logits.argmax(-1) == dynamic.argmax(-1)).sum()),
                  mean_top1=probs.max(-1).values.mean().item(),
                  mean_entropy=float(torch.special.entr(probs).sum(-1).mean().item()))
        for p in run.order(points):
            run.tags["p"] = p
            gold = oracle(probs, p)
            for phase in run.order(["op", "post", "full"]):
                g = graphs[p, phase]
                for fn, _ in g.values():
                    if phase == "full":
                        step.poison()
                    fn()
                old = g["old"][1][1] if phase == "full" else g["old"][1]
                for arm, (_, out) in g.items():
                    y = out[1] if phase == "full" else out
                    same = torch.equal(logits, out[0]) if phase == "full" else True
                    run.write("check", request=i, phase=phase, arm=arm, same_logits=same,
                              pair=fidelity(y, old), reference=fidelity(y, gold),
                              kept_mean=float((y>0).sum(-1).float().mean()))
                funcs = {arm: z[0] for arm, z in g.items()}
                run.bench(funcs, phase, request=i, blocks=11 if phase == "full" else 21,
                          prep="evict" if phase == "op" else None)
            del run.tags["p"]
    run.write("complete", peak=torch.cuda.max_memory_allocated(), hw=telemetry())


@torch.inference_mode()
def main(args):
    filename = args.out / f"{args.model}-{args.run}.jsonl.gz"
    seed = 820391 + args.run*5000 + 100*int(args.model == "tiny")
    with session(filename, seed, [str(HERE/k) for k in FILES]) as run, tvm_ffi.use_torch_stream():
        air = Air()
        model = language_model(args.model, torch.float16).cuda()
        run.tags = dict(pr=2752, model=args.model, run=args.run)
        run.write("configuration", metadata=model_info(args.model), git=VERSIONS, binaries=air.hashes,
                  corpus=CORPUS, data=HASHES["data.zip"], layer="after lm_head",
                  smoke=args.smoke, ffi=tvm_ffi.__version__)
        for b in run.order([16] if args.smoke else BATCHES):
            run.tags.update(batch=b)
            ids, requests = select(args.model, args.run, b, 1 if args.smoke else 6)
            run.write("requests", windows=ids)
            print(run.tags, flush=True)
            torch.cuda.reset_peak_memory_stats()
            measure(run, model, air, requests, args.smoke)
            gc.collect()
            torch.cuda.empty_cache()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=("tiny", "qwen"), required=True)
    p.add_argument("--run", type=int, required=True)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--out", type=Path, default=RESULTS/"air_model")
    main(p.parse_args())
