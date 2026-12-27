"""Frozen PR frame and released workloads. No reads from the timing directories."""
from collections import Counter
import csv
from dataclasses import asdict
import json
from pathlib import Path

import yaml

from .build import HERE, NATIVE, ENTRIES, ensure_swe, entries

# Per-entry manual review of source_baseline, wrapper, workload and upstream PR.
# The first frame is the earlier 34 attempted tasks, of which 32 completed.
PILOT = (1, 4, 14, 20, 31, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 67, 74, 80, 94,
         97, 103, 107, 109, 111, 115, 121, 128, 133, 134, 146, 148, 152, 157, 158)
SHORT = (22, 86, 88, 89, 90, 96, 119, 141, 142, 143)
OUT = (14, 16, 20, 22, 24, 57, 58, 60, 61, 63, 64, 74)
REF = (1, 11, 13, 31, 34, 35, 44, 45, 47, 54, 62, 76, 94, 97, 99, 112, 119, 122, 123,
       140, 149, 152, 156, 157)
HOST = (5, 6, 19, 125, 155)
SKIP = (1, 4)
PRIOR = tuple(i for i in PILOT + SHORT if i not in OUT + REF + SKIP)
NEW = tuple(i for i in NATIVE if i not in REF + HOST)
ACTIVE = PRIOR + NEW
# Use an earlier PyTorch path where the change replaced a composition. Preserve
# dynamic=True where the original path explicitly wrapped the expression.
DYNAMIC = (85, 148)
FAMILIES = {
    "norm": [33, 49, 56, 67, 80, 82, 88, 96, 117, 128, 129, 131],
    "attention": [53, 107, 111, 115, 139, 142],
    "reduction": [7, 8, 9, 36, 41, 89, 103, 133, 141, 153],
    "indexing": [17, 48, 78, 79, 85, 91, 102, 109, 143],
    "quantization": [10, 18, 100, 105, 106, 116, 126, 151, 158],
    "fused/other": [50, 59, 65, 83, 86, 90, 98, 108, 121, 134, 136, 138, 146, 148],
}
FAMILY = {i: k for k, ids in FAMILIES.items() for i in ids}
assert set(FAMILY) == set(ACTIVE), set(ACTIVE) ^ set(FAMILY)

# Only nominate rows the documentation connects with a performance experiment.
# 'table' means a dimension match to the PR text, not identical hardware, a
# complete benchmark grid or evidence the author used this one case as a gate.
TABLE = {
    36: [9, 10], 41: list(range(8)), 48: list(range(16)),
    79: list(range(19)), 82: list(range(9)), 83: list(range(30)),
    85: [0, 3, 6, 8, 10, 11], 91: list(range(9)), 98: list(range(8)),
    100: [9, 10, 11], 129: list(range(8)), 131: list(range(6)),
    136: [0, 1, 2, 3, 5, 6, 7, 8], 151: list(range(4)), 153: [0, 1],
}
BENCH = {18: [0, 1], 10: list(range(8, 14)), 49: list(range(16)), 50: list(range(4)) + list(range(7, 11)),
         53: [1, 2], 102: list(range(27)), 108: [0, 1, 2]}
# Shapes reconstructed from an end-to-end benchmark or its model configuration.
MODEL = {78: [0], 106: list(range(6, 11)), 116: list(range(4)), 117: [0, 1], 126: list(range(7))}


def write(path, rows):
    with Path(path).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def read(path):
    with Path(path).open() as f:
        return list(csv.DictReader(f))


def frame(i, meta):
    if i in OUT:
        return "training or gradient"
    if i in SKIP:
        return "pilot incomplete"
    if i in REF:
        return "reference or alternate"
    if i in HOST:
        return "host or host proxy"
    if i in ACTIVE:
        return "measured"
    if meta["architecture"] not in ("sm70+", "sm75+", "sm80+"):
        return "architecture"
    if i in (27, 28, 29, 30, 55):
        return "non-PyTorch interface"
    return "another variant"


def axes(j, w):
    """Rows, span and contiguous/inner extent used as alignment proxy."""
    if j in (7, 8):
        return w.num_tokens, w.num_experts, w.num_experts
    if j == 9:
        return w.batch_size, w.input_length, w.input_length
    if j == 10:
        return w.batch_size*w.max_token_num, w.hidden_size, w.hidden_size
    if j == 17:
        return w.s*w.b, w.n*w.h, w.h
    if j == 18:
        return sum(a for a, _ in w.data_shapes), w.data_shapes[0][1], w.data_shapes[0][1]
    if j == 33:
        return w.batch_size*w.num_heads, w.head_dim, w.head_dim
    if j in (36, 41):
        return w.batch_size, w.vocab_size, w.vocab_size
    if j == 48:
        return sum(w.seqlens), w.num_kv_heads*w.head_dim, w.head_dim
    if j in (49, 102):
        return w.batch_size, w.hidden_size*getattr(w, "topk", 1), w.hidden_size
    if j == 50:
        return w.batch_size*w.append_len, (w.num_qo_heads+w.num_kv_heads)*w.head_dim, w.head_dim
    if j == 53:
        return w.batch_size*w.num_qo_heads, w.kv_len*w.head_dim_ckv, w.kv_len
    if j == 78:
        return w.nrows_exact*w.nrows_background, w.ncols, w.ncols
    if j == 79:
        return w.batch_size, w.item_size, w.item_size
    if j == 82:
        return w.seq_len*w.num_heads, w.head_size, w.head_size
    if j == 83:
        return w.batch_size, (w.num_qo_heads+w.num_kv_heads)*w.rope_dim, w.rope_dim
    if j == 85:
        return w.size, 1, w.size
    if j == 91:
        return w.batch_size, 1, w.batch_size
    if j == 98:
        return w.channels*(w.t_size+w.cache_t), w.h_size*w.w_size, w.w_size
    if j == 100:
        return w.num_tokens, w.hidden_dim, w.hidden_dim
    if j in (105, 106):
        return w.m*w.topk, w.k*w.n, w.n
    if j == 108:
        return w.n_token, w.n_hidden*w.topk, w.n_hidden
    if j in (116, 117, 129, 131, 151):
        return w.num_tokens, w.hidden_size, w.hidden_size
    if j == 126:
        return w.num_tokens, w.in_features*w.out_features, w.out_features
    if j == 136:
        return w.num_tokens, w.d, w.d
    if j == 138:
        return w.num_reqs, w.vocab_size, w.vocab_size
    if j == 139:
        return w.num_tokens*w.num_heads, w.max_context_len*w.head_size, w.head_size
    if j == 153:
        return w.num_tokens, w.topk*w.hidden, w.hidden
    from experiments.pilot.extension import scale
    from experiments.pilot.sample import geometry
    pr = int(entries()[j].split("/")[1])
    if j in SHORT:
        return 1, scale(pr, w), scale(pr, w)
    x, y = geometry(pr, w)
    return x, y, getattr(w, "hidden_size", getattr(w, "head_size", int(y)))


def features(i, w):
    """Pre-measurement path/semantic strata. No timing or telemetry inputs."""
    d = asdict(w)
    tags = []
    if i == 48:
        lens = w.seqlens
        mode = ("decode" if max(lens) == 1 else "one" if len(lens) == 1 else
                "uniform" if min(lens) == max(lens) else "mixed")
        tags.append(mode)
    if i == 50:
        tags.append("decode" if w.append_len == 1 else "append")
    if i in (111, 115):
        tags.append("decode" if max(a for a, b in w.seq_lens) == 1 else
                    "mixed" if min(a for a, b in w.seq_lens) == 1 else "prefill")
    if i == 79:
        tags.append("wide" if w.item_size % 1024 == 0 else
                    "middle" if w.item_size % 512 == 0 else "other")
    if i == 131:
        tags.append("large" if w.num_tokens >= 256 else "small")
    if i == 153:
        tags.append("aten" if w.topk not in (2, 3, 4) else "specialized")
        tags.append("generic" if w.topk not in (1, 2, 4, 6, 8, 9) else "unrolled")
    if i in (7, 8, 9, 116, 129, 131, 136, 153):
        width = axes(i, w)[2]
        tags.append("vector" if width % (4 if "float32" in str(d.get("dtype")) else 8) == 0
                    else "tail")
    keys = ("use_tokens_per_batch", "rowwise", "contiguous", "distribution", "page_size",
            "partial_rotary_factor", "is_neox", "pattern", "mask", "cache_t", "has_zp",
            "weight_bits", "is_down", "symmetric", "is_scale_transposed", "quant_dtype",
            "layout", "kind", "norm_before_gate", "has_z", "is_rms_norm", "group_size",
            "sliding_window", "use_alibi_slopes", "block_size", "has_beta")
    tags += [f"{k}={d[k]}" for k in keys if k in d]
    if i == 138:
        tags.append("penalties="+str((w.frequency_penalty != 0, w.presence_penalty != 0)))
    return "/".join(tags) or "one"


def rank_grid(cases):
    """Compute policies using a development descriptor and the query set alone."""
    dev, *held = cases
    for c in cases:
        c["size"] = c["rows"] * c["span"]
    small = sorted(held, key=lambda c: (c["size"], c["index"]))
    large = sorted(held, key=lambda c: (-c["size"], c["index"]))
    extremes = []
    while len(extremes) < len(held):
        order = small if len(extremes) % 2 == 0 else large
        extremes.append(next(c for c in order if c not in extremes))

    def edge(c):
        v = c["width"]
        distance = min(abs(v-2**k) for k in range(max(0, v.bit_length()-1), v.bit_length()+1))
        return (0 if distance == 1 and v >= 7 else 1 if v % 8 else 2 if distance == 0 else 3,
                min(small.index(c), large.index(c)), small.index(c))

    boundary = sorted(held, key=edge)
    path = []
    seen = {dev["stratum"]}
    while len(path) < len(held):
        goal = min((c for c in held if c not in path),
                   key=lambda c: (c["stratum"] in seen, extremes.index(c)))
        path.append(goal)
        seen.add(goal["stratum"])
    for name, order in dict(minimum=small, maximum=large, extremes=extremes,
                            boundary=boundary, path=path).items():
        for j, c in enumerate([dev] + order):
            c[name] = j


def generate():
    ensure_swe()
    from experiments.pilot.common import load_py
    old = {r["entry"]: int(r["index"]) for r in read(HERE.parent / "pilot/matrix.csv")
           if r["rows_rank"] == "0"}
    upstream = {int(r["id"]): r for r in read(HERE / "merges.csv")}
    audit, grid = [], []
    for i, e in enumerate(entries()):
        folder = ENTRIES / e
        m = yaml.safe_load((folder / "metadata.yaml").read_text())
        audit.append(dict(id=i, entry=e, pr=m["pr_url"], source=m["source_type"],
                          target=m["target_type"], minimum=m["architecture"],
                          kernel=m["variant_key"], family=FAMILY.get(i, ""),
                          series="pilot" if i in PILOT else "short" if i in SHORT else
                          "native" if i in NATIVE else "other", status=frame(i, m)))
        if i not in ACTIVE:
            continue
        assert upstream[i]["url"].split("/")[-1] == e.split("/")[1]
        assert upstream[i]["merged_at"]
        work = load_py("grid"+str(i), folder / "infra.py").FULL_WORKLOADS
        eligible, tier = next(((v[i], k) for k, v in [("table", TABLE), ("benchmark", BENCH),
                                ("model", MODEL)] if i in v), (list(range(len(work))), "proxy"))
        cases = []
        for idx, w in enumerate(work):
            a, b, width = axes(i, w)
            cases.append(dict(id=i, index=idx, name=w.name, rows=a, span=b,
                              width=int(width), stratum=features(i, w), dev_source=tier if i in NEW
                              else "pilot", documented=int(idx in eligible and tier == "table"),
                              params=json.dumps(asdict(w), sort_keys=True, default=str,
                                                separators=(",", ":"))))
        dev = old[e] if e in old else max(eligible, key=lambda j: cases[j]["rows"]*cases[j]["span"])
        cases.insert(0, cases.pop(dev))
        rank_grid(cases)
        grid.extend(cases)
    assert not [r for r in audit if r["status"] == "another variant" and not any(
        rr["entry"].rsplit("/", 1)[0] == r["entry"].rsplit("/", 1)[0] and
        rr["status"] != "another variant" for rr in audit)]
    assert len({r["pr"] for r in audit if r["status"] == "measured"}) == len(ACTIVE)
    write(HERE / "frame.csv", audit)
    write(HERE / "workloads.csv", grid)
    print(Counter(r["status"] for r in audit))
    for ids in (NEW, PRIOR):
        print(len(ids), sum(r["id"] in ids for r in grid), Counter(
            r["dev_source"] for r in grid if r["id"] in ids and r["minimum"] == 0))


if __name__ == "__main__":
    generate()
