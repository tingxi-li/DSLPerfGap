"""Inspect the generated no-input copy used in the static rejection-sampling case."""
import argparse
import gzip
import hashlib
import json
import re
from pathlib import Path

import numpy as np

from .report import RESULTS, read, save

ARCHIVE = "token_constants.json.gz"
ENTRY = "vllm-project_vllm/14930/e1"
WORKLOAD = "bs256_k3_mid_mismatch"
N = 256*3


def unpack(body):
    """Evaluate only the literal, compare and select nodes. Never import a cache file."""
    lines = body.strip().splitlines()
    assert re.fullmatch(r"def triton_poi_fused__to_copy_\d+\(out_ptr0, xnumel, XBLOCK : tl.constexpr\):", lines[0])
    assert [s.strip() for s in lines[1:8]] == [
        "xnumel = 768", "xoffset = tl.program_id(0) * XBLOCK",
        "xindex = xoffset + tl.arange(0, XBLOCK)[:]", "xmask = xindex < xnumel",
        "x1 = xindex // 3", "x0 = (xindex % 3)", "x2 = xindex"]
    idx = np.arange(N)
    nodes = {"x1": idx//3, "x0": idx % 3}
    for line in lines[8:-1]:
        name, expr = line.strip().split(" = ")
        assert name not in nodes and re.fullmatch(r"tmp\d+", name)
        if expr in ("x0", "x1"):
            nodes[name] = nodes[expr]
        elif match := re.fullmatch(r"tl.full\(\[1\], (-?\d+), tl.int(?:32|64)\)", expr):
            nodes[name] = int(match[1])
        elif match := re.fullmatch(r"(tmp\d+) (==|<) (tmp\d+)", expr):
            a, op, b = match.groups()
            nodes[name] = nodes[a] == nodes[b] if op == "==" else nodes[a] < nodes[b]
        elif match := re.fullmatch(r"tl.where\((tmp\d+), (tmp\d+), (tmp\d+)\)", expr):
            nodes[name] = np.where(*(nodes[key] for key in match.groups()))
        else:
            raise ValueError(expr)
    store = re.fullmatch(r"tl.store\(out_ptr0 \+ \(x2\), (tmp\d+), xmask\)", lines[-1].strip())
    assert store
    return tuple(map(int, nodes[store[1]]))


def programs(cache):
    """Find fragments containing an output pointer, scalar lengths and no input pointer."""
    for path in sorted(cache.glob("??/*.py")):
        text = path.read_text()
        if "draft_token_ids_tensor" not in text or "xnumel = 768\n" not in text:
            continue
        for body in re.findall(r"^def triton_poi_fused__to_copy_\d+\(out_ptr0, xnumel, XBLOCK : tl.constexpr\):"
                               r".*?^    tl.store\([^\n]+", text, re.M | re.S):
            if "xnumel = 768\n" in body:
                yield unpack(body), body


def cases(root):
    for i in range(3):
        data = read(root / "fixed" / f"fixed-14930-{i}.jsonl.gz")
        development = next(r for r in data if r["kind"] == "time")
        assert development["entry"] == ENTRY and development["workload"] == WORKLOAD
        for j in range(24):
            values = {name+"_us": samples[j-3] for name, samples in development["samples"].items()} if j >= 3 else {}
            yield dict(run=i, call=j, seed=development["seed"]+j, warmup=j < 3, **values)


def regenerated(root):
    """Regenerate the CPU lists from the pinned CUDA generator outside all timings."""
    import torch

    from .assets import ENTRIES, ensure_swe
    from .common import load_py
    from .external import harness

    ensure_swe()
    harness()
    infra = load_py("reject_infra", ENTRIES / ENTRY / "infra.py")
    w, = [w for w in infra.FULL_WORKLOADS if w.name == WORKLOAD]
    for row in cases(root):
        torch.manual_seed(row["seed"])
        ids = infra.generate_inputs(w, device="cuda")["draft_token_ids_list"]
        assert len(ids) == 256 and all(len(a) == 3 for a in ids)
        yield row["seed"], tuple(v for group in ids for v in group)


def collect(root):
    from torch._inductor.runtime.cache_dir_utils import cache_dir

    found = dict(programs(Path(cache_dir())))
    archive = []
    for seed, ids in regenerated(root):
        if ids not in found:
            raise RuntimeError(f"Missing generated program for seed {seed}. Keep the static run's Inductor cache.")
        archive.append(dict(seed=seed, ids=ids, body=found[ids]))
    with gzip.open(root / ARCHIVE, "xt", compresslevel=9) as f:
        json.dump(archive, f, separators=(",", ":"))


def tables(root, replay=False):
    with gzip.open(root / ARCHIVE, "rt") as f:
        archive = json.load(f)
    expected = dict(regenerated(root)) if replay else {}
    records = []
    for row, item in zip(cases(root), archive, strict=True):
        assert row["seed"] == item["seed"]
        ids = unpack(item["body"])
        assert len(ids) == N and ids == tuple(item["ids"])
        if replay:
            assert ids == expected[row["seed"]]
        records.append(dict(**row, matched=len(ids), program_sha256=hashlib.sha256(item["body"].encode()).hexdigest()))
    assert len({r["program_sha256"] for r in records}) == len(records) == 72
    save(root / "token_constants.csv", records)


def repeated(root):
    with gzip.open(root / ARCHIVE, "rt") as f:
        values = {r["seed"]: r["ids"] for r in json.load(f)}
    records = []
    for i in range(3):
        static = read(root / "fixed" / f"fixed-14930-{i}.jsonl.gz")
        original = next(r for r in static if r["kind"] == "time")
        for mode in ("vary", "repeat"):
            log = read(root / f"tokens_{mode}{i}.jsonl.gz")
            t, = [r for r in log if r["kind"] == "time"]
            assert t["workload"] == WORKLOAD and t["entry"] == ENTRY and t["mode"] == mode and t["run"] == i
            assert t["order"] == original["order"] and t["seed"] == original["seed"]
            assert t["valid"] == {"target": True, "compile": True}
            calls = [r for r in log if r["kind"] == "call"]
            assert len(calls) == 24
            for j, r in enumerate(calls):
                seed = original["seed"] + (j if mode == "vary" else 0)
                assert r["input_seed"] == seed and r["call"] == j and r["ids"] == values[seed]
                metrics = [m for m in r["metrics"] if m["graph_input_count"] is not None]
                row = dict(run=i, mode=mode, call=j, seed=seed, warmup=j < 3, graphs=len(metrics),
                           graph_ids=" ".join(m["compile_id"] for m in metrics),
                           graph_s=sum(m["entire_frame_compile_time_s"] or 0. for m in metrics))
                if j >= 3:
                    row.update({k+"_us": v[j-3] for k, v in t["samples"].items()})
                records.append(row)
    save(root / "token_calls.csv", records)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=RESULTS)
    flags = p.add_mutually_exclusive_group()
    flags.add_argument("--collect", action="store_true", help="Match generated programs to regenerated inputs on CUDA")
    flags.add_argument("--replay", action="store_true", help="Recheck archived input IDs using CUDA")
    args = p.parse_args()
    if args.collect:
        collect(args.out)
    tables(args.out, args.replay)
