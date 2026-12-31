"""Archive the rejected TopK occupancy intervention outside the timing data."""
import ast
import gzip
import json
from pathlib import Path

from experiments.merge.residency_design import GROUPS, seed
from comparison import ROOT as BASELINE, read


def check(root, run, digest):
    """Require actual occupancy endpoint failures, never classify arbitrary errors."""
    machine = read(root / "results/bounds_machine.csv")
    events = [json.loads(line) for line in (run / "state/events.jsonl").read_text().splitlines(keepends=True)
              if line.endswith("\n")]
    rows, files = [], []
    for group, (dtype, n) in GROUPS.items():
        ident = "preflight-residency-" + group
        start, stop = [t for t in events if t["job"] == ident]
        assert start["phase"] == "begin" and stop["phase"] == "error" and stop["code"] == 1
        assert start["log"] == stop["log"]
        cmd = start["command"]
        assert cmd[cmd.index("--group") + 1] == group and "--smoke" in cmd
        folder = Path(cmd[cmd.index("--out") + 1])
        assert folder.parent == root / "attempts" and folder.name.startswith("residency_h100_")
        partial = folder / f"{group}-3.jsonl.gz"
        with gzip.open(partial, "rt") as f:
            env, = map(json.loads, f)
        assert env["kind"] == "env" and env["gpu"] == "NVIDIA H100 PCIe"
        assert env["seed"] == seed(group, 3)
        hw = env["hw"]
        assert (hw["sm"], hw["mem"], hw["other"]) == (825, 1593, 0)
        for file, expected in env["digest"].items():
            base = root.parent / "pilot" if file in ("PROTOCOL.md", "assets.py", "common.py") else root
            assert digest(base / file) == expected, file
        log = run / "logs/measure" / stop["log"]
        trace = log.read_text()
        assert 'residency_driver.py"' in trace and "in cutoff" in trace
        last = trace.splitlines()[-1]
        assert last.startswith("AssertionError: ")
        attrs, zero, maximum = ast.literal_eval(last.removeprefix("AssertionError: "))
        assert attrs["max_dynamic"] > 0 and 0 < maximum <= zero
        assert zero != 4 or maximum >= 4
        prior, = [t for t in machine if t["arm"] == "prior" and t["kernel"] == "selection"
                  and int(t["dimension"]) == 2 and int(t["precision"]) == dtype]
        assert int(prior["registers"]) == attrs["registers"]
        blocked = [t for t in events if t["phase"] == "blocked" and t.get("panel") == group
                   and t["reason"] == "occupancy preflight failed"]
        assert len({t["job"] for t in blocked}) == len(blocked) == 3
        reference = set()
        for trial in range(3):
            name = f"{group}-{trial}.jsonl.gz"
            assert not (root / "results/residency" / name).exists()
            with gzip.open(BASELINE / "merge/results/residency" / name, "rt") as f:
                orig, panel, case, setup = [json.loads(next(f)) for _ in range(4)]
            assert orig["gpu"] == "NVIDIA A100-SXM4-40GB" and orig["seed"] == seed(group, trial)
            assert panel["group"] == group and panel["run"] == trial and not panel["smoke"]
            assert case["kind"] == "case" and setup["kind"] == "setup"
            d = panel["cutoff"]
            observed = setup["description"]
            for tag, size, active in (("minus", d-1, 4), ("four", d, 4), ("three", d+1, 3),
                                      ("low", d, 3), ("high", d+1, 3)):
                cfg = observed[tag]
                assert (cfg["threads"], cfg["dynamic"], cfg["active"]) == (512, size, active)
            reference.add((d, panel["meta"]["registers"]))
        (d, registers), = reference
        rows.append(dict(group=group, dtype=dtype, n=n, threads=512, a100_registers=registers,
                         a100_four_bytes=d, a100_three_bytes=d+1, h100_registers=attrs["registers"],
                         h100_static_bytes=attrs["static_shared"], h100_max_dynamic_bytes=attrs["max_dynamic"],
                         h100_active_at_zero=zero, h100_active_at_max=maximum,
                         decision="incompatible", blocked_runs=len(blocked),
                         sm_mhz=hw["sm"], mem_mhz=hw["mem"], other=hw["other"],
                         attempt=folder.name, log=log.name, partial=partial.name))
        for p in (log, partial):
            files.append((p, Path("attempts") / folder.name / p.name))
    return rows, files
