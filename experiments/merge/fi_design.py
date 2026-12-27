"""Additional Git dispatchers. Select cases from documentation and static cutoffs."""
import json

from .design import HERE, rank_grid, write
from .fi_build import OPS

FAMILY = {974: "reduction", 1483: "reduction", 4733: "fused/other", 5614: "fused/other",
          6794: "indexing", 8935: "norm"}


def generate(pr):
    out = []
    def add(n, d, width, path, recorded, **kw):
        out.append(dict(id=pr, index=len(out), name="_".join(map(str, kw.values())),
                        rows=n, span=d, width=width, stratum=path,
                        dev_source="proxy" if pr == 974 else "dimensions",
                        documented=int(recorded), params=json.dumps(kw, separators=(",", ":")),
                        family=FAMILY[pr], note=OPS[pr]))
    if pr in (974, 1483):
        for b, v, p, std in [(64, 128512, 1.0 if pr == 1483 else .9, 1), (1, 128512, 1., 1),
                             (1, 128512, .9, 1), (16, 128512, 1., 1), (64, 128512, .99, 1),
                             (64, 128512, .5, 1), (64, 128512, .99, 5),
                             (64, 65535, .9, 1), (64, 65536, .9, 1), (64, 65537, .9, 1),
                             (128, 32000, .9, 5), (256, 128512, 1., 1), (512, 151936, .7, 2)]:
            add(b, v, v, "full" if p >= 1 else "search", pr == 1483 and p == 1,
                b=b, v=v, p=p, std=std)
    elif pr == 4733:
        for t, w in [(16384, 8192), (4096, 8192), (1, 8192), (16, 8192), (128, 8192),
                     (4096, 2048), (4096, 4088), (4096, 4096), (4096, 4104), (4096, 4864),
                     (4096, 5632), (4096, 11008), (4096, 14336)]:
            add(t, w, w//8, "tail" if w > 2048 and w % 2048 else
                "cap" if w > 2048 else "unchanged", w == 8192 and t >= 4096,
                t=t, w=w, dtype="f16")
    elif pr == 5614:
        for t, w in [(64, 14336), (1, 4096), (1, 14336), (16, 14336), (128, 14336),
                     (215, 14336), (216, 14336), (217, 14336), (512, 14336), (2048, 4864),
                     (64, 2048), (64, 4864), (64, 5632)]:
            add(t, w, t, "split" if t < 216 and w > 2048 else "base",
                w in (4096, 14336) and t in (1, 16, 64, 128, 512), t=t, w=w, dtype="bf16")
    elif pr == 6794:
        for t, q, k, inter in [(16384, 32, 8, 0), (1, 32, 8, 0), (16, 32, 8, 0),
                               (256, 32, 8, 0), (4096, 32, 8, 0), (8191, 32, 8, 0),
                               (8192, 32, 8, 0), (8193, 32, 8, 0), (16384, 32, 8, 1),
                               (2048, 16, 4, 0), (2048, 16, 4, 1), (2048, 16, 16, 0),
                               (32768, 32, 8, 1)]:
            add(t, (q+k)*128, t, "interleaved" if inter else "neox", t == 16384,
                t=t, q=q, k=k, inter=inter)
    elif pr == 8935:
        for t, w, pad in [(32768, 8192, 0), (1, 768, 0), (128, 768, 0), (1024, 2048, 0),
                          (8192, 2048, 0), (32768, 1024, 0), (32768, 2048, 0),
                          (32768, 4096, 0), (128, 4088, 0), (128, 4096, 0), (128, 4104, 0),
                          (1024, 2048, 64), (8192, 4096, 64)]:
            add(t, w, w//8, "pitched" if pad else "compact",
                (t == 32768 or w == 2048) and pad == 0, t=t, w=w, pad=pad)
    else:
        raise KeyError(pr)
    assert len(set(x["name"] for x in out)) == len(out) == 13
    rank_grid(out)
    return out


if __name__ == "__main__":
    write(HERE/"dispatch_inputs.csv", [r for p in OPS for r in generate(p)])
