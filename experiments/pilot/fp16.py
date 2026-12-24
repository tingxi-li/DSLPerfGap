"""Exhaust finite binary16 pairs with both orderings, including signed zeros."""
import argparse
from pathlib import Path

import torch

from .common import RESULTS, session
from .model import silu_mul
from .rounding import fused

N = 63488


@torch.inference_mode()
def sweep(run, swapped):
    words = torch.arange(-32768, 32768, device="cuda", dtype=torch.int32)
    all_inputs = words.short().view(torch.float16)
    values = all_inputs[all_inputs.isfinite()]
    assert values.numel() == N == values.view(torch.int16).unique().numel()
    # The second sweep exchanges the rapidly and slowly varying arguments.
    # Every reduction stays in int64, including the final >2^31 counts.
    rows = 128
    other = values.expand(rows, -1).contiguous()
    arms = ["fused", "rounded", "precise"]
    categories = ["reference_zero", "reference_finite_nonzero", "reference_inf"]
    counts = torch.zeros(len(categories), dtype=torch.int64, device="cuda")
    errors = torch.zeros((len(arms), len(categories)), dtype=torch.int64, device="cuda")
    opposite_sign_zero = torch.zeros(len(arms), dtype=torch.int64, device="cuda")
    numerical = torch.zeros_like(opposite_sign_zero)
    wrong_gates = torch.zeros((len(arms), N), dtype=torch.bool, device="cuda")
    for start in range(0, N, rows):
        section = values[start:start+rows, None].expand(-1, N).contiguous()
        x, y = (other, section) if swapped else (section, other)
        reference = silu_mul(x, y)
        zero = reference == 0
        masks = (zero, ~zero & reference.isfinite(), reference.isinf())
        counts += torch.stack([m.sum() for m in masks])
        for i in range(len(arms)):
            out = fused(x, y, mode=i)
            mismatch = out.view(torch.int16) != reference.view(torch.int16)
            errors[i] += torch.stack([(mismatch & m).sum() for m in masks])
            opposite_sign_zero[i] += (mismatch & zero & (out == 0)).sum()
            numerical[i] += (out != reference).sum()
            if swapped:
                wrong_gates[i] |= mismatch.any(dim=0)
            else:
                wrong_gates[i, start:start+rows] = mismatch.any(dim=1)
    assert int(counts.sum()) == N*N
    run.write("enumeration", swapped=swapped, rows=rows, pairs=N*N,
              **dict(zip(categories, counts.tolist())))
    for i, name in enumerate(arms):
        mismatch = int(errors[i].sum())
        bad = values[wrong_gates[i]]
        u = int(opposite_sign_zero[i])
        assert mismatch == int(numerical[i])+u
        item = dict(arm=name, mismatch=mismatch, opposite_sign_zero=u,
                    numerical=int(numerical[i]), gate_values=len(bad),
                    first_gates=bad[:5].tolist(), **dict(zip(categories, errors[i].tolist())))
        run.write("bits", **item)
        print(item, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=RESULTS)
    parser.add_argument("--run", type=int, choices=[0, 1], required=True)
    args = parser.parse_args()
    with session(args.out / f"fp16_{args.run}.jsonl.gz", 444+args.run,
                 ["fp16.py", "rounding.py", "model.py"]) as run:
        sweep(run, bool(args.run))
