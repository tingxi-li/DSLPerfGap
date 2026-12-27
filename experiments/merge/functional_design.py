"""Controlled transcription of the functional grids at three FlagGems merges."""
from itertools import product

NAMES = {952: "argmax", 12858: "all", 12859: "any"}
FILES = {
    952: {"tests/test_reduction_ops.py": "6797d3252cf86279f68f500211da88d674a265ab",
          "tests/accuracy_utils.py": "21f7857b061874d9f615828a97f84fc2d373a521"},
    12858: {"tests/test_all.py": "c42bda18160af55013d1e3e4d5ec56a4869ef35c",
            "tests/accuracy_utils.py": "cee7d58d96fff1358cef84fb903dddee28556341"},
    12859: {"tests/test_any.py": "e309dde3f4d3fb3132eaea2c8fc858ab4a127cd8",
            "tests/accuracy_utils.py": "cee7d58d96fff1358cef84fb903dddee28556341"},
}
TOTALS = {952: 58, 12858: 140, 12859: 196}


def cases(pr, quick):
    types = ["float32"] if quick else ["float16", "float32", "bfloat16"]
    if pr == 952:
        shapes = [(1, 32)] if quick else [(1, 2), (4096, 256), (200, 2560, 3)]
        dims = (1, None) if quick else (0, 1, None)
        for shape, dtype, dim, keep in product(shapes, types, dims, (True, False)):
            yield shape, dtype, dim, keep, "normal", "argmax"
    else:
        shapes = [(2, 32)] if quick else [(1, 2), (4096, 256), (200, 40999, 3)]
        types.append("bool")
        op = NAMES[pr]
        plain = ["normal", "allTrue" if pr == 12858 else "allFalse"]
        axis = plain if pr == 12858 else [*plain, "allTrue"]
        for shape, dtype in product(shapes, types):
            for pattern in plain:
                yield shape, dtype, None, False, pattern, op
            for dim, pattern, keep in product((0, 1), axis, (True, False)):
                yield shape, dtype, dim, keep, pattern, op+"_dim"


def grid(pr):
    items = []
    for quick in (False, True):
        for shape, dtype, dim, keep, pattern, entry in cases(pr, quick):
            items.append(dict(index=len(items), shape="x".join(map(str, shape)), quick=quick,
                              dtype=dtype, dim=dim, keepdim=keep, pattern=pattern, entry=entry))
    assert len(items) == TOTALS[pr]
    assert len({tuple(r.values())[1:] for r in items}) == len(items)
    return items
