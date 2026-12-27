"""Source-only design frozen before any A100 measurements on these changes."""
import csv
import hashlib
import io
import os
from pathlib import Path
from random import Random

HERE = Path(__file__).resolve().parent
CACHE = Path(os.environ.get("TRANSFER_CACHE", "/tmp/rq2-transfer")).resolve()
RESULTS = HERE / "results"
WIDTH = ("ferrum", "luminal", "locus", "scx", "ggml")
LANES = WIDTH + ("goai",)
SPLIT = ("flash", "sgl", "ort", "tona", "foundry")
SCALE = SPLIT[:3]
CASES = LANES + SPLIT
ROUNDS = (0, 1, 2)
SMOKE = 3
BLOCKS = 31
SCOPES = ("evict", "immediate")
ORDERS = (("joint", 3), ("sign", 10), ("ordinary", 11))
BY_CASE = {v["case"]: v for v in csv.DictReader((HERE / "screen.csv").read_text().splitlines())}
assert CASES == tuple(k for k, v in BY_CASE.items() if v["family"] != "out")


def write(path, items):
    items = list(items)
    path.parent.mkdir(parents=True, exist_ok=True)
    out = io.StringIO()
    wr = csv.DictWriter(out, fieldnames=list(dict.fromkeys(k for row in items for k in row)), lineterminator="\n")
    wr.writeheader()
    wr.writerows(items)
    path.write_text(out.getvalue())


def read(path):
    with path.open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def sha(x):
    return hashlib.sha256(x.read_bytes() if isinstance(x, Path) else x).hexdigest()


def seed(k, r):
    return 697331 + 705857 * CASES.index(k) + 1986701 * r


def arms(k, panel):
    first = ["old", "aa", "new"]
    if k in WIDTH:
        return first + ["always", "p1", "p4", "w1", "w4", "w32"]
    if k == "goai":
        return first
    if panel == "legacy":
        return first + ["y2", "y32", "idle2"]
    return first + ["y1", "y2", "y4", "y8", "idle1"]


def spec(k):
    """Rows and work per row. Keep primary, scale and stress pairs separate."""
    settings = []
    if k in LANES:
        m = 131072
        # Locus works on 32-byte payloads and uses a 16-bit scale per unit.
        for n in [m, 2*m, 4096, 32*m]:
            lengths = ((1, 2, 4, 8, 9, 16, 31, 32, 33, 64, 128) if n == m else
                       (1,) if n == 32*m else (1, 4, 32, 64))
            for l in lengths:
                if k == "goai" and n == 32*m:
                    continue  # one CTA per row on both sides
                settings.append(("main", n, l))
    else:
        settings = [("main", n, 8) for n in (4, 16, 32, 64, 128, 256, 512, 1024)]
        if k in SCALE:
            settings += [("legacy", n, l) for n, l in ((256, 32), (4, 2048), (256, 128), (4, 128))]
    return [dict(case=k, index=i, panel=p, m=n, length=l,
                 extent=l * {"locus": 32, "flash": 2048, "sgl": 1024, "ort": 1024,
                             "tona": 16, "foundry": 256}.get(k, 1))
            for i, (p, n, l) in enumerate(settings)]


def pairs(k):
    cells = {(t["m"], t["length"]): t["index"] for t in spec(k)}
    if k in LANES:
        n = 2**17
        candidates = [
            ("primary", (n, 32), (n, 1)), ("equal_work", (n, 32), (32*n, 1)),
            ("double_rows", (2*n, 32), (2*n, 1)), ("few_rows", (4096, 32), (4096, 1)),
            ("interior", (n, 64), (n, 4)), ("many_interior", (2*n, 64), (2*n, 4)),
            ("scale_short", (n, 1), (n*2, 1)), ("scale_long", (n, 32), (n*2, 32)),
            ("threshold8", (n, 9), (n, 8)), ("threshold32", (n, 32), (n, 31)),
            ("longer", (n, 128), (n, 8))]
    else:
        candidates = [
            ("primary", (512, 8), (16, 8)), ("low", (512, 8), (4, 8)),
            ("low32", (512, 8), (32, 8)), ("low64", (512, 8), (64, 8)),
            ("low128", (512, 8), (128, 8)), ("high", (1024, 8), (512, 8)),
            ("high256", (512, 8), (256, 8)), ("fixed_work", (256, 32), (4, 2048)),
            ("fixed_steps", (256, 128), (4, 128))]
    return [dict(case=k, pair=p, a=cells[a], b=cells[b])
            for p, a, b in candidates if a in cells and b in cells]


def order(k, r, scope):
    rng = Random(seed(k, r) + 719171 * SCOPES.index(scope))
    tags = [str(t["index"]) + ":" + a for t in spec(k) for a in arms(k, t["panel"])]
    return [rng.sample(tags, len(tags)) for _ in range(BLOCKS)]


def verify(freeze=False):
    for name, fn in (("settings", spec), ("pairs", pairs)):
        rows = [t for k in CASES for t in fn(k)]
        path = HERE / (name + ".csv")
        if freeze:
            assert not path.exists()
            write(path, rows)
        assert read(path) == [{x: str(y) for x, y in v.items()} for v in rows]
    for k in CASES:
        a, b = (spec(k)[pairs(k)[0][x]] for x in ("a","b"))
        assert pairs(k)[0]["pair"] == "primary"
        assert a["panel"] == b["panel"] == "main"
        if k in WIDTH:
            assert a["m"] == b["m"] == 2**17
            assert spec(k)[pairs(k)[1]["b"]]["m"] == a["m"]*a["length"]
        if k in SPLIT:
            assert a["length"] == b["length"] == 8
    assert len({BY_CASE[k]["repo"] for k in CASES}) == len(CASES)


if __name__ == "__main__":
    from argparse import ArgumentParser
    p = ArgumentParser()
    p.add_argument("--freeze", action="store_true")
    verify(p.parse_args().freeze)
    print(len(CASES), "changes", sum(len(spec(k)) for k in CASES), "workloads",
          sum(len(pairs(k)) for k in CASES), "contrasts")
