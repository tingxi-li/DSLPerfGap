"""A path-restricted first-parent census, including negatives and manual exclusions."""
import json
import os
from pathlib import Path
import re
import subprocess

from .design import HERE, read, rank_grid, write

BASE = Path(os.getenv("MERGE_DATA", "/tmp/merge_study"))
REPOS = {"vllm": ("vllm-project/vllm", "c15c67d0d6536253ce2c146f9007ef9ee03994ef"),
         "sglang": ("sgl-project/sglang", "e5af336a468a79a041fceb286edbeea79764640d")}
PATHS = {"unified": ("vllm", "vllm/v1/attention/ops/triton_unified_attention.py"),
         "decode": ("sglang", "python/sglang/kernels/ops/attention/decode_attention.py"),
         "extend": ("sglang", "python/sglang/kernels/ops/attention/extend_attention.py")}
SKIP = {
    18161: "compiler-version issue outside scope",
    20308: "already in released arm, id 115",
    60418: "ROCm-specific configuration",
    17: "documentation", 278: "model/docs", 471: "logging and new logit cap",
    1845: "HIP-only kernel arguments", 1941: "HIP-only kernel arguments",
    1980: "HIP-only change to decode_attention_fwd",
    3665: "AMD-only prefill",
    26588: "tuning conditional on compute capability >=9",
    27793: "AMD-only tuning", 29677: "AMD-only tuning", 34580: "AMD-only MLA",
    35770: "AMD-only MLA", 41229: "AMD-only", 45099: "AMD-only", 45098: "AMD-only",
    42239: "edits separate unified extend path outside the named API",
    54696: "selected at SM90/100/103 only",
}
UNIFIED = (24390, 31984, 61646, 69170, 69538, 60317)
DECODE = (1138, 2394, 4553, 47410, 56818)
EXTEND = (3731, 8860, 32109)
SETS = {"unified": UNIFIED, "decode": DECODE, "extend": EXTEND}
ACTIVE = UNIFIED+DECODE+EXTEND
FILTER = r"perf|optimi|speedup|improv|faster|speed"
# Metadata is coded only for the development choice. It need not match every flag.
DOCUMENTED = {
    24390: ("model", "GPT-OSS grouped heads and 128-token local window, length proxy"),
    31984: ("model", "GPT-OSS batch 1, 3D decode, total length from long-output examples"),
    61646: ("dimensions", "B1 32k history, window 2048"),
    69170: ("dimensions", "Qwen3-8B shape, KV INT8 per token and head, prefill 8192"),
    69538: ("dimensions", "B32, D256, windowed decode, total length proxy"),
    60317: ("dimensions", "B1 Q32 KV4 D512 prefill 512, BF16"),
    1138: ("proxy", "GQA"),
    2394: ("model", "Llama-3.1-8B B1 and late decode length in the serving example"),
    4553: ("proxy", "grouped decode at moderate batch, dynamic splits on new only"),
    47410: ("dimensions", "GPT-OSS 64/8 D64 B64, fixed 256-token splits, budget 512, no sinks"),
    56818: ("dimensions", "grouped decode, BF16 B16, default budget 8, history proxy"),
    3731: ("model", "Llama2-7B-style full heads, speculative custom mask with visible prefix"),
    8860: ("dimensions", "4096 and sliding_window_size 127, GPT-OSS geometry, no sinks"),
    32109: ("dimensions", "ragged extend 7x16+1x4096, prefix 1024"),
}


def git(repo, *args):
    return subprocess.check_output(["git", "-C", BASE/repo, *args], text=True)


def mine():
    audit, selected = [], {}
    hit = set()
    for kind, (repo, path) in PATHS.items():
        url, head = REPOS[repo]
        lines = git(repo, "log", "--format=%H%x09%cI%x09%s", "--first-parent", "--follow",
                    head, "--", path).splitlines()
        for line in lines:
            sha, date, title = line.split("\t", 2)
            match = re.search(r"\(#(\d+)\)", title)
            pr = int(match[1]) if match else None
            query = bool(pr and re.search(FILTER, title, re.I))
            status = SKIP.get(pr, "include") if query else "not matched"
            audit.append(dict(project=repo, series=kind, sha=sha, timestamp=date, title=title,
                              pr=pr, match=int(query), status=status))
            if not query:
                continue
            hit.add(pr)
            if status != "include":
                continue
            assert pr in SETS[kind] and pr not in selected, (kind, pr)
            prev = git(repo, "rev-parse", sha+"^1").strip()
            paths = git(repo, "diff", "--name-only", prev, sha).splitlines()
            source, = [s for s in paths if s.endswith("/"+Path(path).name) and
                       s.startswith(("vllm/", "python/sglang/srt/", "python/sglang/kernels/"))]
            selected[pr] = dict(pr=pr, project=repo, url=f"https://github.com/{url}/pull/{pr}",
                                operation=kind, title=title, when=date, before=prev, after=sha,
                                path=source, evidence=DOCUMENTED[pr][0], rationale=DOCUMENTED[pr][1])
    assert hit == set(SKIP) | set(ACTIVE)
    assert set(selected) == set(ACTIVE)
    write(HERE/"lineage_frame.csv", audit)
    write(HERE/"lineage.csv", [selected[i] for i in ACTIVE])


def changes():
    return {int(r["pr"]): r for r in read(HERE/"lineage.csv")}


def generate(pr):
    result = []

    def add(n, q, h, k, d, window=0, *, typ="f16", mask=False, splits=8, fixed=False,
            quant=False, tag=""):
        b = len(n)
        assert b == len(q) and all(0 < t <= m for t, m in zip(q, n))
        assert h % k == 0 and h//k in (1, 2, 4, 8)
        params = dict(n=n, q=q, h=h, k=k, d=d, window=window, dtype=typ, mask=mask,
                      splits=splits, fixed=fixed, quant=quant)
        mode = ("decode" if max(q) == 1 else "mixed" if min(q) == 1 else
                "ragged" if min(q) != max(q) else "prefill" if q == n else "extend")
        paths = [mode, "local" if window else "global", "group" if h != k else "mha"]
        if pr in DECODE:
            paths += ["budget" if fixed else "ordinary", "uneven" if max(n) != min(n) else "even"]
        if pr == 3731:
            paths.append("mask" if mask else "causal")
        if pr == 69170:
            paths.append("int8" if quant else "dense")
        if pr in UNIFIED:
            threshold = 1 if pr in (24390, 31984) else min(8, 16//(h//k))
            paths.append("small" if max(q) <= threshold and b <= 16 else "large")
        if pr == 4553:
            paths.append("dynamic" if b >= 8 else "small")
        size = sum(t*(min(m, window) if window else m) for t, m in zip(q, n))
        name = f"b{b}_q{max(q)}_n{max(n)}_{h}h{k}k{d}d_w{window}_{mode}_{typ}"
        if pr in DECODE:
            name += f"_spl{splits}"+("fix" if fixed else "")
        name += ("_mask" if mask else "")+("_int8" if quant else "")+tag
        role = DOCUMENTED[pr][0]
        result.append(dict(id=pr, index=len(result), name=name,
                           rows=size, span=d*h, width=max(n) if pr in DECODE else
                           max(q) if max(q)>1 else max(n), stratum="/".join(paths),
                           dev_source=role, documented=int(not result and role=="dimensions"),
                           params=json.dumps(params, separators=(",", ":")),
                           family="attention", note=DOCUMENTED[pr][1] if not result else ""))

    def same(b, n, q, *args, **kw):
        return add([n]*b, [q]*b, *args, **kw)

    if pr in UNIFIED:
        if pr == 24390:
            same(1, 2048, 2048, 64, 8, 64, 128, typ="bf16")
        elif pr == 31984:
            same(1, 12800, 1, 64, 8, 64, 128, typ="bf16")
        elif pr == 61646:
            same(1, 32768, 1, 32, 8, 128, 2048)
        elif pr == 69170:
            same(1, 8192, 8192, 32, 8, 128, quant=True, typ="bf16")
        elif pr == 69538:
            same(32, 4096, 1, 16, 4, 256, 1024)
        else:
            same(1, 512, 512, 32, 4, 512, typ="bf16")
        d = 256 if pr in (69538, 60317) else 128
        sw = 1024 if d == 256 else 128
        kwargs = dict(quant=pr==69170)
        same(1, 128, 1, 16, 4, d, sw, **kwargs)
        same(1, 4096, 1, 16, 4, d, sw, **kwargs)
        same(1, 4097, 1, 16, 4, d, sw, **kwargs)
        same(16, 1024, 1, 16, 4, d, **kwargs)
        same(17, 1024, 1, 16, 4, d, **kwargs)
        same(1, 4096, 2, 16, 4, d, sw, **kwargs)
        add([1024, 1024, 4096], [1, 1, 2], 16, 4, d, sw, **kwargs)
        add([1024, 1024, 4096], [1, 1, 129], 16, 4, d, sw, **kwargs)
        same(1, 512, 512, 16, 4, d, sw, **kwargs)
        same(1, 2048, 2048, 16, 4, d, sw, **kwargs)
        same(1, 2048, 2048, 16, 4, d, **kwargs)
        same(1, 1024, 1, 8, 8, 64)
    elif pr in DECODE:
        if pr == 1138:
            same(1, 8192, 1, 32, 4, 128)
        elif pr == 2394:
            same(1, 2154, 1, 32, 8, 128)
        elif pr == 4553:
            same(32, 1024, 1, 32, 8, 128)
        elif pr == 47410:
            same(64, 4096, 1, 64, 8, 64, splits=512, fixed=True, typ="bf16")
        else:
            same(16, 4096, 1, 32, 8, 128, typ="bf16")
        for b, n in [(1, 64), (1, 8192), (8, 256), (8, 257), (8, 4096), (64, 128)]:
            same(b, n, 1, 16, 4, 128)
        same(1, 1024, 1, 8, 8, 64)
        same(32, 2048, 1, 8, 8, 128)
        add([64]*7+[4096], [1]*8, 32, 4, 128, tag="_uneven")
        if pr in (47410, 56818):
            for b in [1, 4, 16]:
                same(b, 9216, 1, 32, 8, 128, splits=128, fixed=True, typ="bf16")
        else:
            for b in [1, 4, 16]:
                same(b, 4095, 1, 32, 4, 128, typ="bf16")
    elif pr in EXTEND:
        if pr == 3731:
            same(1, 2052, 4, 32, 32, 128, mask=True)
        elif pr == 8860:
            same(1, 4096, 4096, 64, 8, 64, 128, typ="bf16")
        else:
            add([1040]*7+[5120], [16]*7+[4096], 16, 4, 128)
        custom = pr == 3731
        window = 128 if pr == 8860 else 0
        for n, q in [(1024, 1), (1024, 2), (1024, 128), (1024, 129), (4096, 512)]:
            same(1, n, q, 16, 4, 128, window, mask=custom)
        add([1024]*4, [1, 1, 1, 129], 16, 4, 128, window, mask=custom)
        add([1024]*4, [16, 16, 16, 512], 16, 4, 128, window, mask=custom)
        same(8, 1088, 64, 16, 4, 128, window, mask=custom)
        same(1, 2048, 2048, 16, 4, 128, window, mask=custom)
        same(1, 1024, 1024, 16, 4, 128)
        same(8, 2052, 4, 16, 4, 128)
        same(1, 512, 512, 8, 8, 64)
    else:
        raise KeyError(pr)
    assert len(result) == len({r["name"] for r in result}) == 13, pr
    rank_grid(result)
    return result


if __name__ == "__main__":
    mine()
    write(HERE/"lineage_inputs.csv", [c for i in ACTIVE for c in generate(i)])
