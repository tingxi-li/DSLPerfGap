"""Define the external test matrix using workload declarations only."""
import csv
import json
import re

import yaml

from .assets import ENTRIES, ensure_swe
from .common import HERE, load_py


def geometry(pr, w):
    """Proxies for work along and across independent rows, by released task.

    These are ordinal workload features within each PR, not FLOP estimates.
    For variable lengths use the provided extent or its declared expectation.
    """
    if pr == 12642:
        return w.batch_size * w.n_heads, w.seq_len * w.head_dim
    if pr == 14869:
        sz = w.num_heads * w.head_dim
        span = sz*w.d_state if w.state == "ssm" else (sz+2*w.n_groups*w.d_state)*(w.d_conv-1)
        return w.num_gens * w.num_layers, span
    if pr == 1456:
        return w.B*w.SQ, w.V
    if pr == 2790:
        return w.s*w.b, w.n**2
    if pr == 1025:
        return w.n_rows, (w.qkv_len if w.row_lengths == "uniform" else 50)*w.dim
    if pr == 1112:
        return w.batch_size*w.num_groups, w.num_channels*w.hidden_size//w.num_groups
    if pr == 1130:
        return w.BT, w.V
    if pr in (1171, 169, 16397, 26207):
        return w.M, w.N
    if pr in (1208, 618, 673):
        return w.BT, w.hidden_size
    if pr == 135:
        return w.B*w.T, w.D*(1+w.V/(w.B*w.T))
    if pr == 195:
        return w.batch_size*w.seq_len, w.size*w.out_features
    if pr == 384:
        return w.bsz*w.seq_len, (w.num_q_heads+w.num_kv_heads)*w.head_dim
    if pr == 731:
        return w.n_rows, w.hidden_size
    if pr == 2894:
        return w.E*w.N, w.K
    if pr == 26318:
        return w.bs*(w.s_img+w.s_txt), w.num_heads*w.head_dim
    if pr == 26818:
        return w.bs, w.seq_len
    if pr == 9477:
        return w.num_tokens, w.hidden_size*w.topk
    if pr == 14431:
        return w.num_seqs*w.num_query_heads, w.max_seq_len*w.head_size
    if pr == 14930:
        return len(w.num_draft_tokens), 1+sum(w.num_draft_tokens)/len(w.num_draft_tokens)
    if pr in (16828, 20308):
        q = sum(i for i, j in w.seq_lens)
        return q*w.num_query_heads, sum(i*j for i, j in w.seq_lens)*w.head_size/q
    if pr == 22375:
        return w.num_tokens, (w.num_heads+w.num_kv_heads)*w.head_size
    if pr == 29210:
        return w.num_reqs, w.vocab_size
    if pr == 29345:
        return w.N*w.B, w.L*(w.P if w.kind == "q" else w.V)
    if pr == 42290:
        return w.M*w.top_k, w.rank*(w.K+w.N_per_slice*w.num_slices)
    if pr == 42527:
        return w.m, w.topk
    if pr == 44340:
        return w.num_ids, w.hidden
    if pr in (7386, 8248):
        return w.qweight_rows, w.qweight_cols
    raise ValueError(pr)


def sample():
    ensure_swe()
    manifest = json.loads((ENTRIES / "manifest.json").read_text())
    seen, matrix, audit = set(), [], []
    for e in manifest["entries"]:
        key = e["entry_id"]
        directory = ENTRIES / key
        meta = yaml.safe_load((directory / "metadata.yaml").read_text())
        repo, pr, _ = key.split("/")
        src, target = meta["source_type"], meta["target_type"]
        arch = meta["architecture"]
        reason = None
        if target != "triton" or src not in ("triton", "pytorch"):
            reason = "language"
        elif not re.fullmatch(r"sm(70|75|80)\+", arch):
            reason = "architecture"
        elif (repo, pr) in seen:
            reason = "same PR"
        else:
            infra = load_py("infra_" + pr, directory / "infra.py")
            work = infra.FULL_WORKLOADS
            if len(work) < 6:
                reason = "fewer than six workloads"
            else:
                seen.add((repo, pr))
                cases = {}
                for i in [round(j*(len(work)-1)/5) for j in range(6)]:
                    a, b = geometry(int(pr), work[i])
                    cases[i] = dict(index=i, name=work[i].name, rows=a, span=b, scale=a*b)
                dev = max(cases, key=lambda i: cases[i]["scale"])
                targets = [i for i in cases if i != dev]
                # Prefer few parallel rows, then more work per row. For
                # attention, prefer cases with the fewest queries (including
                # decode). A test of a simple heuristic, with no learned weights.
                rank = sorted(targets, key=lambda i: (cases[i]["rows"], -cases[i]["span"]))
                size = sorted(targets, key=lambda i: cases[i]["scale"])
                for i in [dev] + targets:
                    matrix.append(dict(entry=key, source=src, change=meta["variant_key"],
                                       **cases[i], rows_rank=0 if i == dev else 1+rank.index(i),
                                       size_rank=0 if i == dev else 1+size.index(i)))
        audit.append(dict(entry=key, source=src, target=target, minimum=arch,
                          decision=reason or "included"))
    return audit, matrix


def generate():
    for name, rows in zip(("exclusions", "matrix"), sample()):
        with (HERE / f"{name}.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
        print(name, len(rows))


if __name__ == "__main__":
    generate()
