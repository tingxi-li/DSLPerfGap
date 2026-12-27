"""Reported input grids, plus 12 new tests for each actual CUDA pair."""
import json
from .design import HERE, rank_grid, write
from .native_build import records


def generate(pr):
    api = records()[pr]["api"]
    out = []

    def add(documented, n, d, width, stratum, **kw):
        p = dict(n=n, d=d, **kw)
        out.append(dict(id=pr, index=len(out), name="_".join(map(str, p.values())),
                        rows=n, span=d, width=width, stratum=stratum, documented=int(documented),
                        params=json.dumps(p, separators=(",", ":")), family=api))

    if api == "dynamic":
        # A matched deployment size. The motivating PRs report end-to-end results.
        add(True, 16384, 4096, 4096, "bf16", dtype="bf16")
        for n, d, dtype in [(1, 4096, "bf16"), (16, 4096, "bf16"),
                            (4096, 1023, "f32"), (4096, 1024, "f32"), (4096, 1025, "f32"),
                            (4096, 4096, "f32"), (4096, 1024, "f16"), (4096, 4096, "f16"),
                            (4096, 1024, "bf16"), (4096, 4096, "bf16"),
                            (4096, 14336, "bf16"), (2048, 768, "f32")]:
            add(False, n, d, d, dtype, dtype=dtype)
    elif api == "group":
        documented = ([(8192, 6144), (65536, 256), (1024, 6144), (333, 128), (1, 128)]
                      if pr == 55330 else [(13359, 2688), (32767, 128), (32768, 128), (65537, 128)])
        for n, d in documented:
            add(True, n, d, n, "odd" if n % 2 else "even", g=128, dtype="bf16")
        for n, d, g, dtype in [(1, 6144, 128, "bf16"), (32, 4096, 128, "bf16"),
                               (256, 2688, 128, "bf16"), (13357, 2688, 128, "bf16"),
                               (13358, 2688, 128, "bf16"), (13360, 2688, 128, "bf16"),
                               (4095, 128, 128, "bf16"), (4096, 128, 128, "bf16"),
                               (4097, 128, 128, "bf16"), (4096, 4096, 64, "bf16"),
                               (4096, 4096, 128, "f32"), (4096, 4096, 128, "f16")]:
            stratum = "odd" if n % 2 else "even"
            if g != 128 or dtype == "f32":
                stratum = "fallback"
            add(False, n, d, n, stratum, g=g, dtype=dtype)
    elif api == "routing":
        for i in reversed(range(13)):
            add(True, 2**i, 512, 512, "direct", k=10, dtype="bf16", renorm=0)
        for n, d, k, renorm, dtype in [(1, 512, 1, 0, "bf16"), (1, 512, 32, 0, "bf16"),
                                        (4096, 512, 1, 0, "bf16"), (4096, 512, 32, 0, "bf16"),
                                        (4096, 512, 10, 1, "bf16"), (4096, 512, 10, 0, "f32"),
                                        (4096, 512, 10, 0, "f16"), (8192, 512, 10, 0, "bf16"),
                                        (4096, 511, 10, 0, "bf16"), (4096, 513, 10, 0, "bf16"),
                                        (4096, 256, 10, 0, "bf16"), (4096, 1024, 10, 0, "bf16")]:
            add(False, n, d, d, "other" if d != 512 else "renorm" if renorm else "direct",
                k=k, dtype=dtype, renorm=renorm)
    elif api == "awq":
        for n, d in [(4096, 28672), (4096, 6144), (4096, 4096), (14336, 4096)]:
            add(True, n, d, d//8, "g128", g=128)
        for n, d, g in [(128, 64, 128), (128, 256, 128), (1024, 1024, 128),
                        (4096, 960, 128), (4096, 1024, 128), (4096, 1088, 128),
                        (1024, 4096, 128), (1024, 8192, 128), (8192, 1024, 128),
                        (4096, 4096, 64), (4096, 4096, 32), (4096, 4096, 4096)]:
            add(False, n, d, d//8, "g"+str(g), g=g)
    else:
        raise KeyError(pr)
    assert len(out) == len({r["name"] for r in out}) and sum(1-r["documented"] for r in out) == 12
    # The whole gate precedes the 12 queries. Rank those queries only.
    rank_grid([out[0]]+[x for x in out if not x["documented"]])
    for r in out:
        if r["documented"]:
            r.update(size=r["rows"]*r["span"], minimum=0, maximum=0, extremes=0, boundary=0, path=0)
    return out


if __name__ == "__main__":
    write(HERE/"native_inputs.csv", [x for pr in records() for x in generate(pr)])
