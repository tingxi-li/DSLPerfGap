"""Check the two FP32 divisions of the INT8 group quantization reference.

This does not import the CUDA extensions and emits no comparative timings.
Shape, random seed and storage type match probe block zero.
"""
import json

from .build import HERE, RESULTS
from .native_bench import make
from .native_design import generate
from .stats import data, write_csv

OUT = RESULTS/"oracle"/"int8.jsonl.gz"


def inspect(pr, row, seed):
    import torch
    torch.manual_seed(seed)
    a = json.loads(row["params"])
    inputs = []

    def take(x, *_):
        inputs.append(x)
    op, oracle = make(pr, a, take, "before")
    op()
    new, scale = oracle()
    t = inputs[0].float().view(a["n"], -1, a["g"])
    peak = t.abs().amax(-1).clamp_min(1e-10)
    s = (peak.double()/127.).float()
    q = (t.double()/s.double().unsqueeze(-1)).float().clamp(-128, 127).to(torch.int8)
    scalar = peak / 127.
    reciprocal = peak * torch.full_like(peak, 1./127.)
    out = (t / scalar.unsqueeze(-1)).clamp(-128, 127).to(torch.int8)
    return dict(pr=pr, index=row["index"], name=row["name"], seed=seed,
                groups=peak.numel(), values=t.numel(),
                old_scale_bad=int((scalar != s).sum()), old_int_bad=int((out != q).sum()),
                old_scale_vs_mul=int((scalar != reciprocal).sum()),
                new_scale_bad=int((scale != s).sum()), new_int_bad=int((new.view_as(q) != q).sum()))


def run():
    import torch
    from experiments.pilot.common import session, telemetry
    with session(OUT, 3300000000, [str(HERE/p) for p in
                                  ("oracle_check.py", "native_bench.py", "fg_ops.py",
                                   "native_design.py", "native_inputs.csv")]) as log:
        for pr in (55330, 56478):
            for row in generate(pr):
                seed = 3_300_000_000 + pr*1000 + row["index"]*100
                test = inspect(pr, row, seed)
                torch.cuda.synchronize()
                log.write("comparison", **test, hw=telemetry())
    report()


def report(dest=RESULTS/"tables"):
    rows = [{k: v for k, v in x.items() if k not in ("kind", "s", "hw")}
            for x in data(OUT) if x["kind"] == "comparison"]
    assert len(rows) == sum(len(generate(pr)) for pr in (55330, 56478))
    write_csv(dest/"quant_oracle.csv", rows)
    totals = {k:sum(x[k] for x in rows) for k in ("groups", "values", "old_scale_bad", "old_int_bad",
                                                "old_scale_vs_mul", "new_scale_bad", "new_int_bad")}
    print(totals)
    assert not (totals["new_scale_bad"] or totals["new_int_bad"])


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--report", action="store_true")
    if p.parse_args().report:
        report()
    else:
        run()
