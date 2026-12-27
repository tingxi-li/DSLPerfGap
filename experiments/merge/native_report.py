"""Assess the independent native-grid follow-up with whole-grid admission."""
from collections import defaultdict
import json
import statistics as st

from .analyze import THRESH, DEV, DEFAULT
from .build import RESULTS
from .native_build import records
from .native_design import generate
from .policies import strategy_rows, summarize
from .stats import data, two_arm, write_csv


def report(root=RESULTS, dest=DEFAULT):
    prs, cells, times, decisions, costs = [], [], [], [], []
    for pr, d in records().items():
        group = dict(study="native", id=pr, pr=pr, project=d["project"], operation=d["api"],
                     url=d["url"], independent=int(pr != 20331), proxy=int(d["api"]=="dynamic"))
        grid = generate(pr)
        tests = defaultdict(list)
        for r in range(3):
            records_run = data(root/"native"/f"{pr}-{r}.jsonl.gz")
            task = records_run[1]
            assert (task["id"], task["run"], task["batch"]) == (pr, r, "native")
            entries = {x["index"]: x for x in records_run if x["kind"] in ("time", "failed")}
            assert list(entries) == task["schedule"]
            assert len(entries) == len(grid)
            cost = {x["index"]: x["elapsed_s"] for x in records_run if x["kind"] == "cost"}
            for row in grid:
                k = row["index"]
                x = entries[k]
                assert x["workload"] == row["name"]
                t = dict(**group, index=k, name=row["name"], run=r, seconds=cost[k],
                         gate=row["documented"], valid=int(x.get("valid", False)))
                if x["kind"] == "time":
                    assert len(x["checks"]) == 10
                    assert t["valid"] == all(q["passed"] for q in x["checks"])
                    t.update(two_arm(x, 12, 72))
                    t.update(exact=int(all(q["checks"]["pair"]["exact"] for q in x["checks"])))
                tests[k].append(t)
                times.append(t)
        sample = []
        for row in grid:
            i = row["index"]
            a, b, c = tests[i]
            usable = all(x["valid"] for x in (a, b, c))
            cell = dict(**group, index=i, name=row["name"], dev=row["documented"],
                        size=row["size"], stratum=row["stratum"], valid=int(usable),
                        **{k: row[k] for k in ("minimum", "maximum", "extremes", "boundary", "path")})
            if usable:
                for j, t in enumerate([a, b, c]):
                    for k in ("ratio", "lo", "hi", "old_us", "new_us", "delta", "seconds"):
                        cell[k+str(j)] = t[k]
                harm = min(b["lo"], c["lo"]) > THRESH
                cell.update(alarm=int(a["ratio"]>THRESH), harmed=int(harm),
                            harm2=int(harm and min(b["delta_lo"], c["delta_lo"])>2),
                            adjusted=int(min(b["family_lo"],c["family_lo"])>THRESH),
                            gain=int(max(b["hi"],c["hi"])<=1/DEV), exact=int(min(x["exact"] for x in (a,b,c))))
            cells.append(cell)
            sample.append(cell)
        dev = [c for c in sample if c["dev"]]
        held = [c for c in sample if not c["dev"]]
        p = dict(**group, complete=int(all(c["valid"] for c in sample)),
                 n_valid=sum(c["valid"] for c in sample), n_dev=len(dev), n_held=len(held),
                 n_harm=sum(c.get("harmed",0) for c in held))
        if all(x["valid"] for x in dev):
            for r in range(3):
                ratios = [x["ratio"+str(r)] for x in dev]
                gain = 1/st.geometric_mean(ratios)
                worst = max(ratios)
                p.update({f"gain{r}":gain, f"worst{r}": worst, f"pass{r}":int(gain>=DEV and worst<=THRESH)})
            p.update(repeated=int(all(p["pass"+str(r)] for r in range(3))),
                     primary=int(p["complete"] and p["pass0"]))
        if p["complete"]:
            p.update(harm=int(p["n_harm"]>0), harm2=max(x["harm2"] for x in held),
                     adjusted=max(x["adjusted"] for x in held),
                     n_alarm=sum(x["alarm"] for x in held), n_exact=sum(x["exact"] for x in sample))
        if p.get("primary"):
            decisions.extend(strategy_rows(p, held))
        prs.append(p)
    for tag, selected in [("new", [p for p in prs if p["independent"]]),
                          ("table", [p for p in prs if not p["proxy"]])]:
        costs.extend(summarize(selected, decisions, tag))
    for name, table in [("measurements", times), ("prs", prs), ("cells", cells),
                        ("policy_prs", decisions), ("policies", costs)]:
        write_csv(dest/f"native_{name}.csv", table)
    return prs


if __name__ == "__main__":
    for r in report():
        print(r["pr"], r["n_valid"], r.get("primary"), r.get("repeated"), r.get("n_harm"))
