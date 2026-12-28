"""Query the original 512-thread TopK kernels on Ada. No timings or graph edits."""
from pathlib import Path
import os

from experiments.merge.bounds_build import validate
from experiments.merge.bounds_call import Pair, make
from experiments.merge.build import HERE
from experiments.merge.residency import capture
from experiments.merge.residency_design import GROUPS, ROWS, seed
from experiments.merge.residency_driver import attributes, capacity, function, gpu, read_node, selection
from experiments.pilot.common import session, telemetry


def main():
    root = Path(os.environ["ADA_ROOT"]) / "diagnostics/residency"
    path = root / (os.environ["ADA_UUID"] + ".jsonl.gz")
    code = [Path(__file__).resolve(), *(HERE / f for f in ("bounds_build.py", "bounds_call.py",
            "residency.py", "residency_design.py", "residency_driver.py", "locked.sh"))]
    with session(path, 60314, code) as run:
        device = gpu()
        builds = validate(local=True)
        assert {b["arch"] for b in builds} == {"89"}
        assert (device["sm"], device["max_threads"], device["max_blocks"]) == (142, 1536, 24)
        run.write("configuration", device=device, builds=builds, required_blocks=4)
        for key, (dtype, n) in GROUPS.items():
            config = dict(m=5, k=32, ordered=0)
            # Follow the original commissioning input in the smoke slot.
            x = make(dict(shape=f"{max(ROWS)}x{n}", count=max(ROWS) * n, dtype=dtype),
                     seed(key, 3) + 795612303)
            for arm in ("cap", "new"):
                probe = Pair(x[:5], config, arm)
                graph = capture(probe)
                node = read_node(selection(graph))
                assert tuple(node.block) == (512, 1, 1) and node.shared == 0 and probe.safe()
                f = function(node)
                limit = capacity(f, 512, 0)
                assert 0 < limit <= device["max_threads"] // 512 < 4
                run.write("capacity", group=key, arm=arm, block=list(node.block), grid=list(node.grid),
                          function=attributes(f), dynamic=node.shared, max_active=limit, hw=telemetry())
                print(key, arm, "max_active", limit, "registers", attributes(f)["registers"], flush=True)
        run.write("outcome", status="infeasible", reason="four_512_thread_blocks_exceed_sm_limit")


if __name__ == "__main__":
    main()
