"""Synthetic coverage probe of real Git changes, independent of the released frame."""
from collections import Counter
import json
import math

from .design import HERE, rank_grid, write
from .snapshots import history

SKIP = {
    4437: "new module without an old implementation",
    4412: "before is an unimplemented stub on NVIDIA",
    5871: "patch needs triton.experimental.tle.extract_tile (unavailable)",
    10929: "new NVIDIA path explicitly requires SM90",
}
GROUPS = {
    "reduction": [952, 1174, 1205, 1571, 2084, 2087, 4130, 4304, 4618, 5067,
                  6692, 10926, 12858, 12859],
    "indexing": [1046, 3686, 4113, 4579, 5496, 12861],
    "fused/other": [1175, 1485, 2985, 3079, 4511],
    "attention": [1972, 2179, 3564],
    "norm": [2308, 11370],
    "quantization": [3688, 4267, 4319, 6432],
}
FAMILY = {i: name for name, ids in GROUPS.items() for i in ids}
# Shape links only. Some results are relative to Torch or a vendor-specific
# baseline and may show losses. No inference about original acceptance gates.
GRID = {3079, 10926}
PROXY = {952, 1046, 1485, 1571, 2985, 3564, 5067, 5496}
SPECIAL = {1046: "performance-related fix", 1972: "opt-in interface",
           5067: "backend refactor", 10926: "memory optimization"}
RED = (952, 1174, 2084, 2985, 4130, 4304, 4511, 4618, 12858, 12859)
SORT = (1571, 2087, 5067, 6692, 10926)


def generate(pr):
    """First entry is the development input. Sizes proxy element/operation count."""
    out = []
    origin = "proxy" if pr in PROXY else "grid" if pr in GRID else "dimensions"

    def add(count, span, width, path, **kw):
        idx = len(out)
        tag = "_".join(str(v) if not isinstance(v, tuple) else "x".join(map(str, v))
                       for v in kw.values())
        out.append(dict(id=pr, index=idx, name=tag, rows=count, span=span, width=width,
                        stratum=path, dev_source=origin,
                        documented=int(idx == 0 and origin == "dimensions"),
                        params=json.dumps(kw, separators=(",", ":")),
                        family=FAMILY[pr], note=SPECIAL.get(pr, "")))

    if pr in RED:
        shape = ((64, 512, 512) if pr in (4130, 4511) else
                 (1024, 4096) if pr == 4304 else (4096, 4096))
        choices = [(shape, int(pr != 4618)), ((64, 64), 1), ((1, 4096), 1),
                   ((512, 4095), 1), ((512, 4096), 1), ((512, 4097), 1),
                   ((128, 8192), 1), ((128, 8193), 1), ((1024, 256), 0),
                   ((4097, 256), 0), ((64, 4096, 64), 1), ((32, 511, 128), 1),
                   ((1024, 1024), 1)]
        dtype = "f16" if pr in (4130, 4511, 4618, 12858, 12859) else "f32"
        for j, (s, d) in enumerate(choices):
            axis = ((1, 2) if j == 11 else (0, 1)) if pr == 4130 else (d,)
            width = math.prod(s[i] for i in axis)
            path = ("all" if len(axis) == len(s) else
                    "inner" if axis[-1] == len(s)-1 else "first" if d == 0 else "middle")
            if pr == 4130 and path not in ("all", "inner"):
                path = "outer"
            dt = "bool" if j == 12 and pr in (4130, 12858, 12859) else dtype
            add(math.prod(s)//width, width, width, path+"_"+dt, shape=s, axes=axis, dtype=dt)
    elif pr in SORT:
        dev = (8, 65536) if pr == 10926 else (1024, 1024)
        for j, (m, w) in enumerate([dev, (64, 64), (1, 1024), (256, 511), (256, 512),
                                    (256, 513), (64, 1023), (64, 1025), (32, 4096),
                                    (16, 4097), (1024, 64), (256, 256), (8, 8192)]):
            d = 0 if j == 10 else 1
            dt = ("i32" if pr == 6692 and j not in (7, 10, 11)
                  or pr == 10926 and j in (3, 4, 8) else "f32")
            if pr == 1571:
                mode = "min" if j in (1, 8) else "max" if j in (6, 11) else "median"
            elif pr == 5067:
                mode = "nan50" if j in (7, 8) else "finite" if j in (1, 3, 12) else "nan10"
            else:
                mode = "desc" if j in (5, 11) else "asc"
            add(m, w, (m, w)[d], f"{d}_{dt}_{mode}", shape=(m, w), dim=d, dtype=dt, mode=mode)
    elif pr in (2308, 11370):
        cases = [(1024, 65536, 0), (1, 4096, 0), (128, 4095, 0), (128, 4096, 0),
                 (128, 4097, 0), (128, 8192, 0), (128, 8193, 0), (16, 32768, 0),
                 (16, 32769, 0), (2048, 896, 0), (2048, 2048, 0), (4096, 5120, 0),
                 (1, 65536, 0)] if pr == 2308 else [
                     (2048, 512, 64), (1, 512, 0), (64, 512, 64), (2048, 512, 0),
                     (2048, 511, 64), (2048, 513, 64), (2048, 1024, 64), (2048, 1024, 0),
                     (128, 4095, 64), (128, 4096, 64), (128, 4097, 64), (128, 8192, 0),
                     (4096, 2048, 128)]
        for m, w, pad in cases:
            add(m, w, w, ("loop" if w > 4096 else "compact" if not pad else "pitched"),
                m=m, w=w, pad=pad, dtype="bf16" if pr == 11370 else "f16")
    elif pr == 1175:
        for m, n, p, q in [(64, 64, 64, 64), (1, 1, 1, 32), (16, 16, 16, 16),
                           (16, 64, 16, 63), (16, 64, 16, 64), (16, 64, 16, 65),
                           (32, 33, 8, 64), (8, 32, 64, 33), (1, 2048, 1, 1024),
                           (1024, 1, 2048, 1), (1, 256, 64, 64), (64, 64, 1, 256),
                           (32, 128, 64, 128)]:
            add(m*p, n*q, q, "broadcast" if 1 in (m, n, p, q) else "matrix",
                a=(m, n), b=(p, q))
    elif pr == 1205:
        for w in [65536, 64, 1023, 1024, 1025, 4095, 4096, 4097, 65535, 65537,
                  262144, 1048576, 4194304]:
            add(1, w, w, "real", w=w)
    elif pr in (1046, 5496):
        for t, w, pattern in [(4096, 1024, "random"), (1, 128, "random"), (128, 1024, "random"),
                              (512, 1023, "random"), (512, 1024, "random"), (512, 1025, "random"),
                              (4096, 128, "sorted"), (4096, 1024, "sorted"), (4096, 2048, "random"),
                              (128, 2048, "minor"), (2048, 256, "minor"),
                              (4096, 1024, "hot" if pr == 1046 else "reverse"),
                              (4096, 1024, "one" if pr == 1046 else "stride")]:
            add(t, w, w, "minor" if pattern == "minor" else "major",
                rows=8192, t=t, w=w, pattern=pattern)
    elif pr == 4579:
        for b, k, w, t, style in [(2, 256, 64, 4096, "pair"), (1, 32, 16, 1, "pair"),
                                  (2, 64, 63, 1024, "pair"), (2, 64, 64, 1024, "pair"),
                                  (2, 64, 65, 1024, "pair"), (1, 4096, 512, 32768, "slice"),
                                  (4, 512, 128, 512, "slice"), (1, 8192, 896, 2048, "first"),
                                  (1, 8192, 2048, 2048, "first"), (1, 64, 64, 4096, "first"),
                                  (2, 256, 64, 4096, "repeat"), (4, 128, 32, 128, "pair"),
                                  (8, 128, 128, 4096, "pair")]:
            add(b*t, w, w, "pair" if style == "repeat" else style, b=b, k=k, w=w, t=t, style=style)
    elif pr == 12861:
        for t, bins, pattern in [(4096, 512, "random"), (64, 512, "random"), (1024, 511, "random"),
                                 (1024, 512, "random"), (1024, 513, "random"), (4096, 8192, "random"),
                                 (65536, 512, "random"), (65536, 512, "one"), (65536, 512, "hot"),
                                 (1048576, 8192, "random"), (1048576, 8192, "one"),
                                 (4096, 512, "weighted"), (65536, 512, "weighted")]:
            add(t, 1, bins, "weighted" if pattern == "weighted" else "count",
                t=t, bins=bins, pattern=pattern)
    elif pr == 1485:
        for t, e, k, renorm in [(4096, 128, 2, 0), (1, 8, 2, 0), (8, 3, 2, 0), (8, 64, 2, 0),
                                 (512, 127, 2, 0), (512, 128, 2, 0), (512, 129, 2, 0),
                                 (512, 256, 2, 0), (4096, 128, 2, 1), (4096, 128, 8, 1),
                                 (4096, 256, 8, 1), (8192, 64, 4, 0), (64, 160, 6, 0)]:
            add(t, e, e, f"{e>128}_{renorm}", t=t, e=e, k=k, renorm=renorm)
    elif pr == 6432:
        for m, n, k, g, dt in [(1024, 4096, 4096, 16, "f16"), (4, 16, 8, 2, "f16"),
                                (4, 16, 8, 2, "f32"), (1, 128, 128, 16, "f16"),
                                (31, 256, 128, 16, "f16"), (32, 256, 128, 16, "f16"),
                                (33, 256, 128, 16, "f16"), (32, 63, 256, 32, "f16"),
                                (32, 64, 256, 32, "f16"), (32, 65, 256, 32, "f16"),
                                (1, 4096, 4096, 16, "f16"), (128, 4096, 4096, 128, "f16"),
                                (16, 11008, 4096, 128, "bf16")]:
            add(m, n*k, m if n == 256 else n, dt, m=m, n=n, k=k, g=g, dtype=dt)
    elif pr == 4319:
        for t, w, g, col in [(32768, 4096, 128, 0), (1, 4096, 128, 0), (8, 1024, 128, 0),
                             (127, 4096, 128, 0), (128, 4096, 128, 0), (129, 4096, 128, 0),
                             (512, 3968, 128, 0), (512, 4096, 128, 0), (512, 4224, 128, 0),
                             (4096, 7168, 128, 0), (4096, 4096, 128, 1), (4096, 4096, 64, 0),
                             (4096, 4096, 256, 0)]:
            add(t, w, w//g, f"{g}_{col}", t=t, w=w, g=g, col=col)
    elif pr == 3079:
        for t, w, mult in [(4096, 1280, 4), (1, 1280, 4), (16, 1280, 4), (64, 1280, 4),
                           (255, 1280, 4), (256, 1280, 4), (257, 1280, 4), (512, 2560, 4),
                           (1024, 4096, 4), (2048, 1280, 4), (1024, 7168, 4),
                           (256, 1280, 2), (2048, 4096, 2)]:
            add(t, w*mult, t, str(mult), t=t, w=w, mult=mult)
    elif pr == 4113:
        for t, k, b, pages, mask in [(8192, 128, 32, 640, 0), (1, 128, 1, 32, 0),
                                     (8, 128, 8, 32, 0), (64, 127, 4, 256, 0),
                                     (64, 128, 4, 256, 0), (64, 129, 4, 256, 0),
                                     (256, 128, 16, 640, 0), (4096, 128, 32, 640, 1),
                                     (4096, 128, 32, 640, 0), (8192, 256, 16, 1280, 0),
                                     (128, 256, 16, 128, 1), (4096, 64, 4, 640, 0),
                                     (4096, 512, 4, 640, 0)]:
            add(t, k, k, f"{t == b}_{mask}", t=t, k=k, b=b, pages=pages, mask=mask)
    elif pr == 3686:
        for b, s, page in [(256, 128, 64), (1, 1, 16), (1, 256, 16), (15, 128, 64),
                           (16, 128, 64), (17, 128, 64), (128, 256, 16), (256, 128, 16),
                           (256, 1, 16), (8, 127, 64), (8, 128, 64), (8, 129, 64), (64, 512, 64)]:
            add(b, s*512, b, f"{page}_{b>16}", b=b, s=s, page=page)
    elif pr == 3688:
        for t, page, fmt, mask in [(65536, 64, "float", 0), (1, 16, "float", 0),
                                   (16, 16, "float", 0), (127, 64, "float", 0),
                                   (128, 64, "float", 0), (129, 64, "float", 0),
                                   (4096, 16, "float", 0), (4096, 64, "float", 0),
                                   (4096, 64, "float", 1), (4096, 64, "ue8m0", 0),
                                   (4096, 64, "ue8m0", 1), (65536, 16, "float", 0),
                                   (16384, 16, "ue8m0", 0)]:
            add(t, 512, t, f"{page}_{fmt}", t=t, page=page, fmt=fmt, mask=mask)
    elif pr == 4267:
        for b, s, page, gather in [(16, 4096, 128, 0), (1, 1, 128, 0), (8, 16, 128, 0),
                                   (8, 127, 128, 0), (8, 128, 128, 0), (8, 129, 128, 0),
                                   (8, 1024, 128, 0), (8, 4096, 1024, 0), (8, 4096, 128, 128),
                                   (8, 4096, 128, 1), (16, 4096, 128, 256),
                                   (32, 4096, 128, 0), (16, 1024, 128, 0)]:
            add(b, (gather or s)*512, gather or s, f"{page}_{gather>0}",
                b=b, s=s, page=page, gather=gather)
    elif pr in (1972, 3564):
        for b, q, kv, pitch, mixed in [(1, 512, 512, 0, 0), (1, 1, 128, 0, 0),
                                       (8, 1, 2048, 0, 0), (4, 127, 256, 0, 0),
                                       (4, 128, 256, 0, 0), (4, 129, 256, 0, 0),
                                       (4, 128, 256, 1, 0), (8, 1, 2048, 1, 0),
                                       (1, 512, 512, 1, 0), (3, 2, 256, 0, 1),
                                       (3, 1, 256, 0, 0), (8, 128, 2048, 0, 1),
                                       (8, 128, 2048, 0, 0)]:
            path = "mixed" if mixed else "decode" if q == 1 else "prefill"
            add(q+b-1 if mixed else q*b, kv, q, f"{path}_{pitch}",
                b=b, q=q, kv=kv, pitch=pitch, mixed=mixed)
    elif pr == 2179:
        for b in [256, 1, 4, 8, 16, 32, 63, 64, 65, 128, 255, 257, 512]:
            add(b, 8*128*128, b, "small" if b <= 64 else "large", b=b)
    else:
        raise KeyError(pr)
    assert len(out) == len(set(r["name"] for r in out)) == 13, pr
    rank_grid(out)
    return out


if __name__ == "__main__":
    assert set(FAMILY) == set(history())-set(SKIP)
    data = [c for pr in sorted(FAMILY) for c in generate(pr)]
    write(HERE / "history_inputs.csv", data)
    print(len(data), Counter(r["dev_source"] for r in data if r["index"] == 0))
