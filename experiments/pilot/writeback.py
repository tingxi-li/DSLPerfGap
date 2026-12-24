"""Route the final write through the existing distributed reduction tile.

Only for the tested, integral-tile shapes of the two historical snapshots.
Keep both original kernels intact for the counterfactual.
"""
import difflib
from pathlib import Path

from .assets import DATA
from .common import load_py, ROOT


def edit(path: Path):
    original = path.read_text()
    assignment = "                    C[bx, t * blk + j] = T.cast("
    assert original.count(assignment) == 1
    start = original.index(assignment)
    stop = original.index("    return func", start)
    # The RHS still rounds to FP16. Storing that value in the FP32 tile and
    # copying back to FP16 preserves all finite half values exactly.
    result = (original[:start] + original[start:stop].replace("C[bx, t * blk + j]", "tile[j]")
              + "                T.copy(tile, C[bx, t * blk:(t + 1) * blk])\n" + original[stop:])
    return result, list(difflib.unified_diff(original.splitlines(), result.splitlines(), n=2))


def reuse_tile(op):
    assert op in ("softmax", "log_softmax")
    source = ROOT / "experiments" / "cliff" / "opt" / f"{op}_tilelang.py"
    edited, diff = edit(source)
    path = DATA / "codegen" / f"{op}_reuse.py"
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text(edited)
    return load_py(f"{op}_reuse", path), diff
