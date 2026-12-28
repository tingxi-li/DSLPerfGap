"""Check SM89 graph edits, three confirmations per input and both old-control comparisons."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
import re
from unittest.mock import patch

from experiments.merge import residency_report as protocol
from experiments.merge.bias_check import check_time
from experiments.merge.bounds_build import validate as libraries
from experiments.merge.bounds_nodes import machine
from experiments.merge.design import read
from experiments.merge.graph_report import by
from experiments.merge.residency_design import GROUPS, PREP, check, schedule, seed
from experiments.merge.stats import data, write_csv

from .occupancy import ARM, COMPARE, NAME, design, device, validate

HERE = Path(__file__).resolve().parent


def parse(root, group, r):
    folder = root.parent / "attempts" / (NAME + "_preflight") if r == 3 else root / NAME
    raw = data(folder / f"{group}-{r}.jsonl.gz")
    env, header = raw[:2]
    assert env["seed"] == seed(group, r)
    for name in ("ADA_RESIDENCY.md", "occupancy.py"):
        assert env["digest"][name] == sha256((HERE / name).read_bytes()).hexdigest()
    assert (header["kind"], header["group"], header["run"], header["smoke"]) == ("panel", group, r, r == 3)
    assert header["study"] == NAME and header["builds"] == libraries(root)
    assert all(t["arch"] == "89" for t in header["builds"])
    assert header["codes"] == read(root / "bounds_machine.csv")
    lut = machine(header["codes"])
    device(header["device"])
    d = header["cutoff"]
    assert header["meta"]["dynamic"] == d and header["meta"]["active"] == 3
    assert header["meta"]["identical"] and header["meta"]["threads"] == 512
    assert header["flat"] == raw[-2]["flat"] and raw[-2]["count"] == 72 and raw[-2]["kind"] == "complete"
    ids = {}
    records = iter(raw[2:-2])
    for j, entry in enumerate(schedule(group, r)):
        q = design(entry)
        block = [next(records) for _ in range(4 if r == 3 else 8)]
        for row in block:
            assert (row["pos"], row["index"], row["group"], row["run"]) == (j, q["index"], group, r)
        a, setup, first, *timed, end = block
        assert a["kind"] == "case" and a["params"] == q and setup["kind"] == "setup"
        assert a["flat"] == end["flat"] and 0 <= a["ties"] <= q["m"] and 0 <= a["dups"] <= q["m"]
        assert all(re.fullmatch("[a-f0-9]{64}", a[k]) for k in ("flat", "ref"))
        assert ids.setdefault(q["m"], (a["flat"], a["ref"])) == (a["flat"], a["ref"])
        info = setup["description"]
        validate(q, info, setup["nodes"], d, lut)
        samples = {}
        with patch.object(protocol, "ARMS", ARM):
            protocol.validate_outputs(dict(first, ordered=q["ordered"]), "first")
            for t, out in zip(timed[::2], timed[1::2], strict=True):
                phase = t["phase"]
                assert phase not in samples
                samples[phase] = check_time(t, ARM, phase, PREP[phase], 1, 31)
                protocol.validate_outputs(dict(out, ordered=q["ordered"]), phase)
        assert end["kind"] == "finish" and end["elapsed"] >= setup["elapsed"] > 0
        assert (not samples if r == 3 else samples.keys() == PREP.keys())
        yield dict(**q, run=r, pos=j, cutoff=d, uuid=env["board"]["uuid"], flat=a["flat"], reference=a["ref"],
                   prior_limit=info["cap"]["active"], landed_limit=info["new"]["active"],
                   restricted=info["two"]["active"], prior_regs=info["cap"]["registers"],
                   landed_regs=info["new"]["registers"], ties=a["ties"], dups=a["dups"]), info, samples
    assert len(ids) == 36 and not list(records)


def conclusions(arms, label):
    def decision(name, expected):
        return arms[name][label] == expected
    confirmed = decision("declaration", "gain")
    transition = decision("restrict", "loss")
    prior = decision("before", "loss")
    controls = decision("below", "bounded") and decision("placebo", "bounded")
    converged = decision("after", "bounded")
    return dict(confirmed=int(confirmed), transition=int(transition), prior=int(prior), neutral=int(controls),
                converged=int(converged), crossing=int(transition and controls),
                joint=int(confirmed and transition and prior and controls and converged))


def report(root, dest):
    jobs = [design(q) for q in check()]
    assert len(jobs) == 288 and sum(x["primary"] for x in jobs) == 1
    checked, measures = [], []
    with patch.object(protocol, "CONTRAST", COMPARE):
        for group in GROUPS:
            smoke = list(parse(root, group, 3))
            assert len(smoke) == 72
            uid, = {t["uuid"] for t, _, _ in smoke}
            for r in range(3):
                for item, info, samples in parse(root, group, r):
                    assert item["uuid"] == uid
                    checked.append(item)
                    measures.extend(protocol.contrasts(item, info, samples))
    assert len(checked) == 864 and len(measures) == 288 * 3 * 2 * 8 * 2
    assert all(len({t["flat"] for t in v}) == 3 for v in by(checked, ("index",)).values())
    cases = [dict(**jobs[i], phase=h, contrast=k, **protocol.decide(v))
             for (i, h, k), v in sorted(by(measures, ("index", "phase", "contrast")).items())]
    paired = []
    for (i, phase), v in sorted(by(cases, ("index", "phase")).items()):
        arms = {t["contrast"]: t for t in v}
        assert arms.keys() == COMPARE.keys() and len(v) == 8
        info = conclusions(arms, "label")
        rigorous = {"strict_" + k: z for k, z in conclusions(arms, "strict").items()}
        paired.append(dict(**jobs[i], phase=phase, **info, **rigorous,
                           **{f"{k}_{name}": arms[k][name] for k in COMPARE for name in ("ratio", "label", "strict")}))
    assert len(cases) == 4608 and len(paired) == 576
    for name, rows in dict(checks=checked, runs=measures, cases=cases, paired=paired,
                           totals=list(protocol.groups(paired)), edges=list(protocol.edges(paired))).items():
        write_csv(dest / f"{NAME}_{name}.csv", rows)
    print("Verified SM89 occupancy control", len(checked), "timed inputs,", len(cases), "contrasts. Rank", protocol.RANK)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=HERE / "results/merge")
    cli.add_argument("--out", type=Path, default=HERE / "results/tables")
    args = cli.parse_args()
    if not __debug__:
        cli.error("Enable assertions")
    report(args.root, args.out)
