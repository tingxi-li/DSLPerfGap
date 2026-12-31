"""Rebuild H100 dispatch predictions separately from the frozen A100 input strata."""
from functools import partial
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from experiments.merge import ggml_design, lm_design, residency_design, topk_design
from experiments.merge.build import HERE, RESULTS
from experiments.merge.design import read
from experiments.merge.stats import write_csv

SMS = 114
ORIGINAL = ggml_design.path


def path(pr, n, rows, stride, k):
    if pr == 15132:
        return "512" if rows < 2 * SMS else "32" if n < 1024 else "128"
    if pr == 28713:
        return topk_design.route(n, rows, sm=SMS)
    return ORIGINAL(pr, n, rows, stride, k)


def generate():
    lm_design.verify()
    with patch.object(lm_design, "rms_plan", partial(lm_design.rms_plan, sm=SMS)), \
            patch.object(lm_design, "parts", partial(lm_design.parts, sm=SMS)):
        yield "lm_grid.csv", [c for pr in lm_design.OPS for c in lm_design.grid(pr)], {"stratum", "path"}
    with patch.object(ggml_design, "path", path):
        yield "ggml_inputs.csv", [c for pr in ggml_design.CASES for c in ggml_design.inputs(pr)], {"stratum", "path"}
    with patch.object(topk_design, "route", partial(topk_design.route, sm=SMS)):
        yield "topk_grid.csv", list(topk_design.grid()), {"new_path", "restore_path", "wide_path", "sort_path"}
    yield "residency_grid.csv", residency_design.cases(), {"waves3", "waves4", "extra"}


def main():
    if HERE != Path(os.environ["STUDY_RUN"]) / "source/experiments/merge" or not __debug__:
        raise SystemExit("Use the measurement copy with assertions enabled")
    RESULTS.mkdir(exist_ok=True)
    with TemporaryDirectory() as folder:
        for name, cases, allowed in generate():
            temp = Path(folder) / name
            write_csv(temp, cases)
            orig = HERE / "provenance/pre_h100" / name
            reference = read(orig if orig.is_file() else HERE / name)
            changed = 0
            for a, b in zip(reference, read(temp), strict=True):
                diff = {k for k in a.keys() | b.keys() if a.get(k) != b.get(k)}
                assert diff <= allowed, (name, a["index"], diff)
                changed += bool(diff)
            dest = RESULTS / ("h100_" + name)
            if dest.exists():
                assert read(dest) == read(temp), name
            else:
                dest.write_bytes(temp.read_bytes())
            print(name, len(cases), "fixed inputs,", changed, "changed prediction rows")


if __name__ == "__main__":
    main()
