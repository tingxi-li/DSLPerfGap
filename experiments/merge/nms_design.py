"""Frozen NMS grids, comparisons and independent oracles. No GPU dependencies at import."""
from dataclasses import dataclass

import numpy as np

from .build import HERE
from .design import read
from .nms_source import CUTS, KERNEL, WRAPPER

PANELS = ("public", "ordinary", "batched")
ORDINARY = (63, 64, 65, 127, 128, 129, 256, 512, 1024, 2048, 4096,
            8192, 12288, 16384, 25000, 32768)
THRESHOLDS = (1000, 5000, 25000)
BATCHED = tuple(sorted([b+d for b in THRESHOLDS for d in (-1, 0, 1)] + [8192, 16384, 20000]))
LABELS = ((1, "even"), (2, "even"), (4, "even"), (10, "even"), (80, "even"),
          (10, "skew"), (80, "skew"))
THRESHOLD = .7
REPEATS = 31
LAUNCHES = 16


@dataclass(frozen=True)
class Input:
    panel: str
    n: int
    geometry: str
    classes: int = 0
    distribution: str = "none"

    @property
    def key(self):
        return f"{self.panel}-{self.n}-{self.geometry}-{self.classes}-{self.distribution}"


def inputs(panel):
    if panel == "public":
        rows = read(HERE/"nms_public.csv")
        items = list(dict.fromkeys((int(t["n"]), int(t["classes"])) for t in rows))
        assert len(items) == 21
        for n, c in items:
            yield Input(panel, n, "uniform", c, "random" if c else "none")
    elif panel == "ordinary":
        for n in ORDINARY:
            for geometry in ("same", "groups", "disjoint"):
                yield Input(panel, n, geometry)
    else:
        assert panel == "batched"
        for n in BATCHED:
            for geometry in ("same", "disjoint"):
                for classes, distribution in LABELS:
                    yield Input(panel, n, geometry, classes, distribution)


def preflight(x):
    if x.panel == "public":
        return (x.n, x.classes) in ((10, 0), (100000, 0), (10, 80), (10000, 10), (200000, 80))
    if x.panel == "ordinary":
        return x.n in (63, 65, 32768)
    return (x.n, x.classes, x.distribution) in ((1000, 1, "even"), (1001, 80, "skew"),
                                                (5000, 10, "even"), (5001, 2, "even"),
                                                (25000, 80, "even"), (25001, 10, "skew"))


def seed(panel, run):
    assert run in range(4)  # 3 is reserved for generated preflight data
    return 230801 + 371 * PANELS.index(panel) + 11 * run


def input_seed(x, run):
    # One prefix of a common score permutation for all nonpublic inputs.
    if x.panel != "public":
        return 69013 + 31 * run
    return seed(x.panel, run) + 101 * list(inputs("public")).index(x)


@dataclass(frozen=True)
class Arm:
    wrapper: str
    native: str
    entry: str
    cutoff: int | None = None

    def path(self, n):
        if self.entry != "batch":
            return self.entry
        return "loop" if self.cutoff is not None and n > self.cutoff else "offset"


ENDPOINTS = {3426: ("early0", "early1"), 4990: ("host1", "host5prev"),
             8766: ("host5", "gpu5"), 8925: ("gpu5", "gpu25")}
ARMS = {}
for pr, names in ENDPOINTS.items():
    for j, name in enumerate(names):
        ab = Arm(WRAPPER[pr][j], KERNEL[pr][j], "batch", CUTS[pr][j])
        assert ARMS.setdefault(name, ab) == ab
ARMS["host25"] = Arm("last", "host", "batch", 25000)
for which in ("host", "device"):
    for method in ("offset", "loop"):
        ARMS[which[0]+method] = Arm("review", which, method)
for name in ("divide", "skip_mul", "skip", "multiply", "host", "device"):
    ARMS[name] = Arm("review" if name in ("host","device") else "legacy", name, "one")
ARMS["legacy0"] = Arm("legacy", "divide", "batch")
ARMS["legacy1"] = Arm("legacy", "skip_mul", "batch")


@dataclass(frozen=True)
class Comparison:
    name: str
    old: str
    new: str
    pr: int = 0

    @property
    def duplicate(self):
        return self.old + "_aa"


def stages(x):
    C = Comparison
    native = C("p8766", "host", "device", 8766)
    mask = (C("p1704", "divide", "skip_mul", 1704), C("triangle", "divide", "skip"),
            C("threshold", "divide", "multiply"))
    endpoint = {pr: C("p"+str(pr), *v, pr) for pr, v in ENDPOINTS.items()}
    path = C("device_path", "dloop", "doffset")
    if x.panel == "ordinary":
        # Separate full-call and fragment control pairs.
        return {"one": (*mask, native), "mask": mask, "suffix": (native,)}
    if x.panel == "public":
        if x.classes:
            return {"batch": (endpoint[8925], path)}
        return {"one": (native,)}
    return {"batch": (*endpoint.values(), C("earlier", "host5", "host25"),
                      C("host_path", "hloop", "hoffset"), path,
                      C("only_loop", "hloop", "dloop"), C("only_offset", "hoffset", "doffset"))}


def labels(comparisons):
    return tuple(dict.fromkeys(key for t in comparisons for key in (t.old, t.duplicate, t.new)))


def implementation(label):
    return label.removesuffix("_aa")


def public_pair(x):
    assert x.panel == "public"
    return ("doffset", "dloop") if x.classes else ("host", "device")


def family(panel):
    # Both confirmation runs, directions and old references. All controls included.
    return 8 * sum(len(v) for x in inputs(panel) for v in stages(x).values())


def generated(x):
    assert x.panel in ("ordinary", "batched")
    i = np.arange(x.n, dtype=np.int64)
    group = {"disjoint": i, "same": i*0, "groups": i%16}[x.geometry]
    xx = (group % 256) * 4
    yy = (group // 256) * 4
    boxes = np.stack((xx, yy, xx+2, yy+2), axis=1).astype(np.float32)
    if x.distribution == "skew":
        classes = np.where(i % 10 < 9, 0, 1 + (i//10) % (x.classes-1))
    else:
        classes = i % max(1, x.classes)
    return boxes, classes, group


def analytic(scores, classes, group):
    """Select the highest-scoring element in every disjoint equivalence class."""
    order = np.argsort(-scores, kind="stable")
    key = group + (1 + group.max()) * classes
    first = np.unique(key[order], return_index=True)[1]
    return order[np.sort(first)]


def greedy(boxes, scores, classes, threshold=THRESHOLD):
    """Class-separated greedy CPU oracle for small survivor sets in the public generator."""
    assert boxes.dtype == scores.dtype == np.float32
    order = np.argsort(-scores, kind="stable")
    keep = np.zeros(len(scores), dtype=bool)
    areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    for c in np.unique(classes):
        todo = order[classes[order] == c]
        while len(todo):
            i, rest = todo[0], todo[1:]
            keep[i] = True
            extent = np.minimum(boxes[i, 2:], boxes[rest, 2:]) - np.maximum(boxes[i, :2], boxes[rest, :2])
            overlap = np.maximum(extent, 0).prod(axis=1)
            iou = overlap / (areas[i] + areas[rest] - overlap)
            todo = rest[iou <= np.float32(threshold)]
    return order[keep[order]]


def counts(labels):
    return [int(k) for k in np.unique(labels, return_counts=True)[1]]


def occupancy(c):
    assert all(n > 0 for n in c)
    return sum(n*n for n in c)/sum(c)**2 if c else 0.


def make_cpu(x, run):
    import torch
    g = torch.Generator(device="cpu").manual_seed(input_seed(x, run))
    if x.panel == "public":
        boxes = torch.cat((torch.rand(x.n, 2, generator=g), torch.rand(x.n, 2, generator=g)+10), dim=1)
        scores = torch.rand(x.n, generator=g)
        idx = torch.randint(0, x.classes or 4, size=(x.n,), generator=g)
        if not x.classes:
            idx.zero_()
        expected = greedy(boxes.numpy(), scores.numpy(), idx.numpy())
    else:
        boxes, lab, group = generated(x)
        scores = (torch.randperm(32768, generator=g)[:x.n]+1).float()/32768
        expected = analytic(scores.numpy(), lab, group)
        boxes, idx = torch.from_numpy(boxes), torch.from_numpy(lab)
    return boxes, scores, idx, expected


SENTINEL = -12345


def expected_mask(x, order, skipped):
    """Each bit tests equality of two box groups. Diagonal words store only later bits."""
    assert len(order) == x.n and x.panel == "ordinary"
    cols = (x.n+63)//64
    rows = np.arange(x.n)
    if x.geometry == "disjoint":
        ans = np.zeros((x.n, cols), dtype="<i8")
    else:
        group = generated(x)[2][order]
        patterns = np.zeros((int(group.max())+1, cols*64), dtype=np.uint8)
        patterns[group, rows] = 1
        words = np.packbits(patterns, axis=1, bitorder="little").view("<i8")
        ans = words[group]
        ans[rows, rows//64] &= np.left_shift(np.int64(-1), rows%64+1)
    if skipped:
        for col in range(1, cols):
            ans[64*col:64*(col+1), :col] = SENTINEL
    return ans
