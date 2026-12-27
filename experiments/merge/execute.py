"""Run inference and control experiments sequentially, one new process per job.

Use locked.sh around this command. To resume a failed job, archive its partial
gzip first. An append-only log documents all attempts, including startup time.
"""
import argparse
from datetime import datetime, timezone
import gzip
import json
import os
from pathlib import Path
import random
import shlex
import subprocess
import sys
import time

from .build import RESULTS


def jobs():
    for model in ("tiny", "q3", "smol17", "q25_3", "mixed"):
        yield ("kv_history", model), ["--model", model]
    for model in ("awq05", "awq15", "awq30", "awq40"):
        yield ("awq", model), ["--model", model]
    for name in ("bridge", "factorial"):
        yield ("air", name), ["--study", name]
    for op in ("routing", "routing0", "moe", "tail", "vector"):
        yield ("controls", op), ["--op", op]
    yield ("group", "group"), []
    for pr in ("12859", "12858"):
        yield ("logic", pr), ["--pr", pr]
    for model in ("tiny", "qwen"):
        yield ("air_model", model), ["--model", model]
        for pr in ("1046", "4579"):
            yield ("lookup", pr+"-"+model), ["--pr", pr, "--model", model]
    for mode in ("grid", "tiny", "qwen"):
        yield ("rank_local", mode), ["--mode", mode]
    for op, models in [("gn", ["resnet", "bit", "unet"]), ("int8", ["convnext", "swin", "pythia"]),
                       ("ln", ["convnext", "swin"])]:
        for model in models:
            yield ("sites", op+"-"+model), ["--op", op, "--model", model]
    for model in ("tiny", "q3", "smol17", "q25_3"):
        yield ("attention_scope", model), ["--model", model]
    for pr in ("4733", "5614", "29512", "26234", "27931"):
        for model in ("tiny", "qwen", "q3", "smol17", "q25_3"):
            yield ("lm_scope", pr+"-"+model), ["--pr", pr, "--model", model]


ALL = dict(jobs())
ARMS = sorted({k[0] for k in ALL})


def complete(path, smoke):
    if not path.exists():
        return False
    with gzip.open(path, "rt") as f:
        rows = [json.loads(line) for line in f]
    if (not rows or rows[0]["kind"] != "env" or rows[-1]["kind"] != "done"
            or {r["smoke"] for r in rows if "smoke" in r} != {smoke}):
        raise ValueError(f"Check incomplete or mismatched record at {path} before resuming")
    return True


def main(args):
    chosen = [k for k in ALL if k[0] in args.study and (not args.only or k[1] in args.only)
              and k[1] not in args.skip]
    if not chosen or set(args.only) - {k[1] for k in chosen}:
        raise ValueError("No such experiment in selected studies")
    if args.smoke and not args.out:
        raise ValueError("Supply a separate --out for smoke runs")
    root = args.out or RESULTS
    if args.smoke and root.resolve() == RESULTS.resolve():
        raise ValueError("Keep smoke tests separate")
    errors = []
    for r in args.run:
        order = chosen[:]
        random.Random(417349+r).shuffle(order)
        for k in order:
            study, name = k
            path = root/study/f"{name}-{r}.jsonl.gz"
            cmd = [sys.executable, "-u", "-m", "experiments.merge."+study, *ALL[k],
                   "--run", str(r), "--out", str(path.parent)]
            if args.smoke:
                cmd += ["--smoke"]
            env = os.environ.copy()
            env.pop("CUDA_LAUNCH_BLOCKING", None)
            if name == "routing0":
                env["CUDA_LAUNCH_BLOCKING"] = "0"
            if args.show:
                print("CUDA_LAUNCH_BLOCKING=0" if name == "routing0" else "env -u CUDA_LAUNCH_BLOCKING",
                      shlex.join(cmd))
                continue
            record = dict(study=study, name=name, run=r, smoke=args.smoke)
            try:
                if complete(path, args.smoke):
                    continue
                stamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
                print("BEGIN", stamp, shlex.join(cmd), flush=True)
                start = time.monotonic()
                status = subprocess.run(cmd, env=env).returncode
                record.update(start=stamp, elapsed_s=round(time.monotonic()-start, 3), exit=status)
                if status or not complete(path, args.smoke):
                    raise RuntimeError(f"worker exited with {status} or incomplete file")
            except Exception as error:
                errors.append((k, r, repr(error)))
                record.update(error=repr(error))
            root.mkdir(exist_ok=True, parents=True)
            with (root/"attempts.jsonl").open("a") as out:
                print(json.dumps(record), file=out)
            print("END", record, flush=True)
    if errors:
        raise RuntimeError(errors)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--run", type=int, nargs="+", choices=(0, 1, 2), default=[0, 1, 2])
    p.add_argument("--study", nargs="+", choices=ARMS, default=ARMS)
    p.add_argument("--only", nargs="+", default=[])
    p.add_argument("--skip", nargs="+", default=[])
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--show", action="store_true")
    p.add_argument("--out", type=Path)
    main(p.parse_args())
