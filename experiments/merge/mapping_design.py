"""Common test coordinates, directions and counterfactuals, independent of timings."""
from argparse import ArgumentParser
from itertools import product
from random import Random

from .build import HERE, RESULTS
from .design import read
from .stats import write_csv

LANE = (43354, 6835)
GRID = (11053, 6998)
PRS = LANE + GRID
KINDS = {43354: "repeat", 6835: "bounds", 11053: "tile", 6998: "sum"}
SCOPES = ("evict", "repeat")
OUT = RESULTS / "mapping"
DRY = HERE / "attempts/mapping_preflight"
SPEC = HERE / "mapping_grid.csv"
EDGES = HERE / "mapping_pairs.csv"
PROCESSES = (3, 0, 1, 2)
BLOCKS = 31
WORK = 512


def seed(pr, r):
    assert pr in PRS and r in PROCESSES
    return 291784 + pr * 7819 + 895519 * r


def arms(pr):
    return ("old", "aa", "new") + (("w1", "w4", "w32") if pr in LANE else ("y2", "y8", "y32", "idle"))


def design(pr):
    if pr in LANE:
        m = (2**17, 2**18, 2**19, 2**20, 2**22)
        lengths = (1, 4, 8, 16, 32, 64)
        limit = 2**24
    else:
        m = (4, 16, 64, 256)
        lengths = (32, 128, 512, 2048)
        limit = 32768
    out = []
    for n, length in product(m, lengths):
        if n * length > limit:
            continue
        units = {43354: 1, 6835: 1, 11053: 1024, 6998: 256}[pr]
        out.append(dict(pr=pr, op=KINDS[pr], index=len(out), m=n, length=length,
                        work=n * length * units, component="lane" if pr in LANE else "block",
                        origin="development" if pr in (43354, 11053) else "transfer"))
    return out


def edges(pr):
    cells = {(q["m"], q["length"]): q["index"] for q in design(pr)}
    main, secondary = (
        (((2**17, 32), (2**17, 1)), ((2**17, 32), (2**22, 1))) if pr in LANE else
        (((256, 32), (4, 2048)), ((256, 128), (4, 128))))
    rows = []

    def add(a, b, label):
        if a not in cells or b not in cells:
            return
        rows.append(dict(pr=pr, pair=len(rows), a=cells[a], b=cells[b], axis=label,
                         a_m=a[0], a_l=a[1], b_m=b[0], b_l=b[1],
                         role="primary" if (a, b) == main else "secondary" if (a, b) == secondary else "scale"))

    for v in sorted({k[0] for k in cells}):
        add((v, 32), (v, 1 if pr in LANE else 128), "fixed_m")
    for v in sorted({k[1] for k in cells}):
        if pr in LANE:
            add((2**17, v), (2**19, v), "fixed_L")
        else:
            add((256, v), (4, v), "fixed_L")
    if pr in LANE:
        add(*secondary, "fixed_W")
    else:
        add(*main, "fixed_W")
        add((256, 128), (16, 2048), "fixed_W")
        add((64, 32), (4, 512), "fixed_W")
    assert sum(e["role"] == "primary" for e in rows) == 1
    assert sum(e["role"] == "secondary" for e in rows) == 1
    return rows


def config(t, arm):
    """Physical dimensions vs effective assignments for the controlled calls."""
    m, length = t["m"], t["length"]
    assert arm in arms(t["pr"])[3:]
    if t["pr"] in LANE:
        width = int(arm[1:])
        grid, block = [WORK, 1, 1], [width, 256 // width, 1]
        active = WORK
        participants = WORK * 256 // width * min(width, length)
        loop = m // (WORK * 256 // width) * max(1, length // width)
        elements = t["work"]
    else:
        launched = 32 if arm == "idle" else int(arm[1:])
        width = 2 if arm == "idle" else launched
        grid, block = [m, launched, 1], [256, 1, 1]
        active = m * width
        participants = active * 256
        loop = length // width
        elements = t["work"] // (4 if t["pr"] == 11053 else 1)
    assert elements == participants * loop
    return dict(grid=grid, block=block, width=width, active=active,
                participants=participants, loop=loop, elements=elements)


def timing_order(pr, r, scope):
    assert r in (0, 1, 2)
    rng = Random(seed(pr, r) + 513971 * SCOPES.index(scope))
    ids = [f'{q["index"]}:{a}' for q in design(pr) for a in arms(pr)]
    return [rng.sample(ids, len(ids)) for _ in range(BLOCKS)]


def verify(record=False):
    for path, fn in ((SPEC, design), (EDGES, edges)):
        rows = [t for pr in PRS for t in fn(pr)]
        if record:
            write_csv(path, rows)
        assert read(path) == [{k: str(v) for k, v in q.items()} for q in rows]
    for pr in PRS:
        for q in design(pr):
            for a in arms(pr)[3:]:
                config(q, a)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--record", action="store_true")
    verify(cli.parse_args().record)
    for p in PRS:
        print(p, len(design(p)), len(edges(p)))
