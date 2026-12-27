"""From process logs to the pre-specified pair and PR endpoints."""
import argparse
from collections import Counter, defaultdict
import json
import math
import statistics as st

from .build import HERE, RESULTS
from .design import NEW, PILOT, PRIOR, SHORT, read
from .fg_design import FAMILY, SPECIAL, generate
from .snapshots import history
from .stats import data, flatten_hw, two_arm, write_csv

THRESH = 1.20
DEV = 1.10
DEFAULT = RESULTS / "tables"


def schema(which):
    if which == "cohort":
        groups = {}
        grid = defaultdict(dict)
        for row in read(HERE/"workloads.csv"):
            i = int(row["id"])
            grid[i][int(row["index"])] = row
        for r in read(HERE / "frame.csv"):
            i = int(r["id"])
            if i not in grid:
                continue
            kind = "new" if i in NEW else "pilot" if i in PILOT else "short"
            entry = r["entry"].split("/")
            project = r["pr"].split("/")[4]
            groups[i] = dict(study=which, series=kind, project=project, pr=int(entry[1]),
                             id=i, family=r["family"], operation=r["kernel"], url=r["pr"],
                             scope=r["source"]+" to "+r["target"])
        assert set(groups) == set(NEW+PRIOR)
    elif which == "history":
        tables = history()
        groups, grid = {}, {}
        for i in sorted(FAMILY):
            r = tables[i]
            groups[i] = dict(study=which, series="history", project="FlagGems", pr=i,
                             id=i, family=FAMILY[i], operation=r["module"], url=r["url"],
                             scope=SPECIAL.get(i, "direct"))
            grid[i] = {r["index"]: r for r in generate(i)}
    elif which == "dispatch":
        from .fi_build import records
        from .fi_design import FAMILY as FAMILY_FI, generate as grid_fi
        groups, grid = {}, {}
        for i, r in records().items():
            groups[i] = dict(study=which, series=which, project="FlashInfer", pr=i, id=i,
                             family=FAMILY_FI[i], operation=r["operation"], url=r["url"],
                             scope="native dispatcher")
            grid[i] = {r["index"]: r for r in grid_fi(i)}
    elif which == "replication":
        from .replication_design import changes, generate as replica_grid
        groups, grid = {}, {}
        for i, r in changes().items():
            cells = replica_grid(i)
            repo = "bitsandbytes" if r["repo"] == "bnb" else "flash-linear-attention"
            groups[i] = dict(study=which, series=which, project=repo, pr=i, id=i,
                             family=cells[0]["family"], operation=r["operation"], url=r["url"],
                             scope="external")
            grid[i] = {c["index"]: c for c in cells}
    elif which == "lineage":
        from .lineage_design import changes, generate as attention_grid
        groups, grid = {}, {}
        for i, r in changes().items():
            groups[i] = dict(study=which, series=which, project=r["project"], pr=i, id=i,
                             family="attention", operation=r["operation"], url=r["url"],
                             scope="native dispatcher")
            grid[i] = {r["index"]: r for r in attention_grid(i)}
    else:
        raise ValueError(which)
    return groups, dict(grid)


def is_exact(which, row):
    if which in ("history", "dispatch", "lineage", "replication"):
        return all(c["checks"]["pair"]["exact"] for c in row["checks"])
    return all(c.get("max_abs_error") == 0 for c in row["checks"])


def read_study(which, root=RESULTS, probes=None, partial=False):
    groups, grid = schema(which)
    count = sum(len(inp)-1 for inp in grid.values())
    runs, process = {}, []
    for i, descriptor in groups.items():
        tested = set(grid[i])
        withdrawn = which == "history" and i == 1174
        if withdrawn and not (root / which / "1174-0.jsonl.gz").exists():
            continue
        if which in ("history", "lineage", "replication") and probes:
            from .fg_bench import probe_status
            folder = probes if which == "history" else root/("check_"+which)
            tested = set(probe_status(folder, i))
        for r in (0, 1, 2):
            if withdrawn and r != 0:
                continue
            f = root / which / f"{i}-{r}.jsonl.gz"
            if not tested or not f.exists() and partial:
                continue
            try:
                rows = data(f)
            except EOFError:
                if partial:
                    continue
                raise
            meta = next(row for row in rows if row["kind"] == "task")
            assert meta["run"] == r and meta["id"] == i and meta["batch"] == which
            assert meta["schedule"] == [row["index"] for row in rows
                                        if row["kind"] in ("time", "failed")]
            assert set(meta["schedule"]) == tested
            if len(tested) == len(grid[i]):
                assert int(grid[i][meta["schedule"][0]]["minimum"]) == 0
            costs = {row["index"]: row for row in rows if row["kind"] == "cost"}
            assert set(costs) == tested
            hw = list(flatten_hw(rows))
            start = next(row for row in rows if row["kind"] == "loaded")["s"]
            dev_i = next(idx for idx, item in grid[i].items() if int(item["minimum"]) == 0)
            process.append(dict(**descriptor, run=r, seconds=rows[-1]["s"], load_s=start,
                                dev_s=costs.get(dev_i, {}).get("elapsed_s"),
                                held_s=sum(y["elapsed_s"] for x, y in costs.items() if x != dev_i),
                                n=len(costs), checks=len(hw), others=max(h["other"] for h in hw),
                                sm_min=min(h["sm"] for h in hw), sm_max=max(h["sm"] for h in hw),
                                mem_min=min(h["mem"] for h in hw), mem_max=max(h["mem"] for h in hw),
                                temp_max=max(h["temp"] for h in hw), watts_max=max(h["watts"] for h in hw)))
            for row in rows:
                if row["kind"] not in ("time", "failed"):
                    continue
                idx = row["index"]
                cost = costs[idx]
                ref = grid[i][idx]
                assert row["workload"] == ref["name"]
                info = dict(**descriptor, index=idx, name=ref["name"], run=r,
                            dev=int(int(ref["minimum"]) == 0), source=ref["dev_source"],
                            seq=meta["schedule"].index(idx), valid=int(row.get("valid", False)),
                            seconds=cost["elapsed_s"], peak_b=cost["allocated"])
                if row["kind"] == "time":
                    assert len(row["checks"]) == 10
                    assert row["valid"] == all(c["passed"] for c in
                                               row["checks"]+row.get("baseline_checks", []))
                    info.update(two_arm(row, len(grid[i])-1, count))
                    info.update(exact=int(is_exact(which, row)), setup_s=sum(row["setup_s"].values()))
                else:
                    info["error"] = str(row.get("error") or row.get("errors"))[-350:]
                assert (i, idx, r) not in runs
                runs[i, idx, r] = info
    return runs, process


def endpoints(which, runs):
    groups, grid = schema(which)
    pairs, prs = [], []
    for i, descriptor in groups.items():
        all_rows = []
        for idx, ref in grid[i].items():
            item = dict(**descriptor, index=idx, name=ref["name"], dev=int(int(ref["minimum"]) == 0),
                        source=ref["dev_source"], documented=int(ref["documented"]),
                        stratum=ref["stratum"], size=float(ref["size"]),
                        **{m: int(ref[m]) for m in ("minimum", "maximum", "extremes", "boundary", "path")})
            cells = [runs.get((i, idx, r), {}) for r in (0, 1, 2)]
            item.update(valid=int(all(x.get("valid") for x in cells)),
                        passes=sum(bool(x.get("valid")) for x in cells))
            for r, x in enumerate(cells):
                for k in ("ratio", "lo", "hi", "old_us", "new_us", "delta", "delta_lo", "delta_hi",
                          "seconds", "exact", "pr_lo", "family_lo", "old_first", "new_first"):
                    if k in x:
                        item[f"{k}{r}"] = x[k]
            if item["valid"]:
                screen, *repeat = cells
                item.update(alarm=int(screen["ratio"] > THRESH),
                            lower=min(x["lo"] for x in repeat), upper=max(x["hi"] for x in repeat),
                            smaller_ratio=min(x["ratio"] for x in repeat),
                            smaller_delta=min(x["delta"] for x in repeat),
                            delta_lower=min(x["delta_lo"] for x in repeat),
                            harmed=int(all(x["lo"] > THRESH for x in repeat)),
                            harm2=int(all(x["lo"] > THRESH and x["delta_lo"] > 2 for x in repeat)),
                            harmed_pr=int(all(x["pr_lo"] > THRESH for x in repeat)),
                            harmed_family=int(all(x["family_lo"] > THRESH for x in repeat)),
                            certified_gain=int(all(x["hi"] <= 1/DEV for x in repeat)),
                            admitted=int(screen["ratio"] <= 1/DEV),
                            repeated=int(all(x["ratio"] <= 1/DEV for x in cells)),
                            exact=int(all(x["exact"] for x in cells)))
            all_rows.append(item)
        pairs.extend(all_rows)
        dev = next(y for y in all_rows if y["dev"])
        valid = [y for y in all_rows if y["valid"]]
        held = [y for y in valid if not y["dev"]]
        complete = len(valid) == len(all_rows)
        result = dict(**descriptor, source=dev["source"], dev_index=dev["index"], dev=dev["name"],
                      complete=int(complete), n=len(all_rows), n_valid=len(valid),
                      n_blocked=len(all_rows)-len(valid), n_held=len(held))
        if valid:
            result.update(n_exact=sum(y["exact"] for y in valid),
                          n_harm_held=sum(y["harmed"] for y in held),
                          any_reversal=int(any(y["certified_gain"] for y in valid) and
                                           any(y["harmed"] for y in valid)),
                          n_harm_all=sum(y["harmed"] for y in valid),
                          n_gain_all=sum(y["certified_gain"] for y in valid))
        if dev["valid"]:
            result.update(dev_gain=1/dev["ratio0"], gain1=1/dev["ratio1"], gain2=1/dev["ratio2"],
                          dev_repeat=dev["repeated"], dev_strict=dev["certified_gain"],
                          admit=dev["admitted"], primary=int(complete and dev["admitted"]))
        if held:
            worst = max(held, key=lambda y: (y["lower"], -y["index"]))
            result.update(maximum_input=worst["name"], maximum_index=worst["index"],
                          largest_lower=worst["lower"], ratio1=worst["ratio1"], ratio2=worst["ratio2"],
                          delta1=worst["delta1"], delta2=worst["delta2"],
                          n_alarms=sum(y["alarm"] for y in held),
                          harm=int(any(y["harmed"] for y in held)),
                          harm2=int(any(y["harm2"] for y in held)),
                          harm_pr=int(any(y["harmed_pr"] for y in held)),
                          harm_family=int(any(y["harmed_family"] for y in held)),
                          full_seconds=sum(y["seconds0"] for y in held))
        prs.append(result)
    return prs, pairs


def multi_gate(prs, pairs):
    rows = []
    for p in prs:
        if not ((p["source"] == "table" and p["series"] == "new") or
                (p["source"] == "dimensions" and p["series"] in ("dispatch", "replication"))):
            continue
        all_y = [x for x in pairs if x["study"] == p["study"] and x["id"] == p["id"]]
        gate = [x for x in all_y if x["documented"]]
        held = [x for x in all_y if not x["documented"]]
        row = {k: p[k] for k in ("study", "project", "pr", "id", "complete", "dev", "url")}
        row.update(n_gate=len(gate), n_held=len(held))
        if p["complete"]:
            gain = 1/st.geometric_mean(x["ratio0"] for x in gate)
            worst = max(x["ratio0"] for x in gate)
            row.update(gain=gain, worst=worst, accepted=int(gain >= DEV and worst <= THRESH),
                       observed_harm=int(any(x["harmed"] for x in held)) if held else None,
                       in_gate_harm=int(any(x["harmed"] for x in gate)))
        rows.append(row)
    return rows


def subsets(prs):
    tests = {
        "new": lambda p: p["series"] == "new",
        "new_table": lambda p: p["series"] == "new" and p["source"] == "table",
        "new_documented": lambda p: p["series"] == "new" and p["source"] != "proxy",
        "pilot": lambda p: p["series"] == "pilot",
        "short": lambda p: p["series"] == "short",
        "released": lambda p: p["study"] == "cohort",
        "dispatch": lambda p: p["study"] == "dispatch",
        "lineage": lambda p: p["study"] == "lineage",
        "replication": lambda p: p["study"] == "replication",
        "lineage_dims": lambda p: p["study"] == "lineage" and p["source"] == "dimensions",
        "history": lambda p: p["study"] == "history",
        "history_direct": lambda p: p["study"] == "history" and p["scope"] == "direct",
        "history_dims": lambda p: p["study"] == "history" and p["source"] == "dimensions",
    }
    for k, cond in tests.items():
        selected = [p for p in prs if cond(p)]
        if selected:
            yield k, selected


def counts(prs):
    rows, thresholds = [], []
    for name, group in subsets(prs):
        complete = [p for p in group if p["complete"]]
        valid = [p for p in complete if p["primary"]]
        rows.append(dict(subset=name, attempted=len(group), complete=len(complete), admitted=len(valid),
                         harms=sum(p["harm"] for p in valid), harm2=sum(p["harm2"] for p in valid),
                         adjusted_pr=sum(p["harm_pr"] for p in valid),
                         adjusted_family=sum(p["harm_family"] for p in valid),
                         repeat=sum(p["dev_repeat"] for p in valid),
                         repeat_harm=sum(p["dev_repeat"]*p["harm"] for p in valid),
                         strict=sum(p["dev_strict"] for p in valid),
                         strict_harm=sum(p["dev_strict"]*p["harm"] for p in valid),
                         all_reversal=sum(p["any_reversal"] for p in complete),
                         n_held=sum(p["n_held"] for p in valid),
                         n_harm_held=sum(p["n_harm_held"] for p in valid)))
        for loss in (1.1, THRESH, 1.3, 1.5):
            for gate in (1.0, 1.05, 1.10, 1.2, 1.25, 1.5, 2., 3., 5.):
                accepted = [p for p in complete if p["dev_gain"] >= gate]
                harm = sum(p["largest_lower"] > loss for p in accepted)
                thresholds.append(dict(subset=name, gain=gate, slowdown=loss, complete=len(complete),
                                       accepted=len(accepted), harmful=harm, other=len(accepted)-harm,
                                       blocked_harm=sum(p["largest_lower"] > loss for p in complete)-harm,
                                       blocked_other=sum(p["dev_gain"] < gate and p["largest_lower"] <= loss
                                                         for p in complete)))
    return rows, thresholds


def analyze(studies=("cohort", "history", "dispatch", "lineage"), dest=DEFAULT, probes=RESULTS/"preflight", partial=False):
    prs, pairs, process, measurements = [], [], [], []
    for which in studies:
        measures, procs = read_study(which, probes=probes, partial=partial)
        measurements.extend(measures.values())
        process.extend(procs)
        p, c = endpoints(which, measures)
        prs.extend(p)
        pairs.extend(c)
    counts_table, sensitivity = counts(prs)
    tables = dict(runs=measurements, processes=process, pairs=pairs, prs=prs,
                  gates=multi_gate(prs, pairs), counts=counts_table, sensitivity=sensitivity)
    for name, rows in tables.items():
        write_csv(dest / (name+".csv"), rows)
    return tables


if __name__ == "__main__":
    from pathlib import Path
    p = argparse.ArgumentParser()
    p.add_argument("--study", nargs="+", default=["cohort", "history", "dispatch", "lineage"])
    p.add_argument("--dest", type=Path, default=DEFAULT)
    p.add_argument("--probes", type=Path, default=RESULTS/"preflight")
    p.add_argument("--partial", action="store_true")
    a = p.parse_args()
    tables = analyze(a.study, a.dest, a.probes, a.partial)
    for row in tables["counts"]:
        print(row)
