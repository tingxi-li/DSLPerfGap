"""Recheck the A100 pilot's two preparation conditions, without a GPU.

Run from the repository with python3 analysis/rq2_mechanism_check.py.
Stdout contains per-configuration results, stderr contains a summary.
The two extracted PRs and the two model-site controls are separate cohorts.
See e27733e:experiments/pilot/{GROUPNORM,PAGED,PROTOCOL}.md for provenance.
"""
import csv
import subprocess
import sys
from collections import Counter, defaultdict

REV = "e27733eec9ab8875d3c12180b8d93f302f4c056c"


def table(name):
    path = f"{REV}:experiments/pilot/results/{name}.csv"
    return csv.DictReader(subprocess.check_output(["git", "show", path], text=True).splitlines())


def records():
    for name, label, fields, ratio in (
        ("group_norm", "GroupNorm #1112", ("batch", "channels", "groups", "length"), "vs_source"),
        ("paged", "PagedAttention #16828", ("totals", "heads", "queries"), "relative"),
    ):
        for row in table(name):
            if row.get("arm", "target") == "target":
                assert row["passed"] == "True"
                key = " ".join(f"{f}={row[f]}" for f in fields)
                yield ("extracted_PR", label, key), row["run"], row["prep"], row, ratio

    # Use only real captured requests. Drop a configuration from both rounds
    # if either round failed the original selection or held-out numeric check.
    def identity(r):
        return r["site"], r["model"], r["tokens"], r["arm"]

    valid = {(identity(r), r["run"]): r["eligible"] == r["held_ok"] == "True"
             for r in table("model_arms")}
    for row in table("measurements"):
        if row["phase"] not in ("replay", "replay_evict") or row["arm"] == "inc":
            continue
        site, model, tokens, arm = identity(row)
        if all(valid[identity(row), run] for run in ("0", "1")):
            prep = "repeat" if row["phase"] == "replay" else "evict"
            yield ("model_site", site, f"{model} tokens={tokens} arm={arm}"), row["run"], prep, row, "relative"


def status(pair):
    if all(lo > 1.2 for _, lo, hi in pair):
        return "slower"
    if all(hi <= 1 / 1.1 for _, lo, hi in pair):
        return "faster"
    return "other"


def analyze():
    cases = defaultdict(dict)
    for key, run, prep, row, ratio in records():
        values = tuple(float(row[k]) for k in (ratio, "lo", "hi"))
        assert (prep, run) not in cases[key] and 0 < values[1] <= values[0] <= values[2]
        cases[key][prep, run] = values
    for (source, name, config), obs in sorted(cases.items()):
        assert len(obs) == 4
        out = dict(source=source, name=name, configuration=config)
        for prep in ("evict", "repeat"):
            pair = [obs[prep, run] for run in ("0", "1")]
            out[prep] = status(pair)
            for run, (point, lo, hi) in enumerate(pair):
                out[f"{prep}_r{run}"] = point
                out[f"{prep}_lo{run}"] = lo
                out[f"{prep}_hi{run}"] = hi
        # Descriptive effect size only. No test of equivalence between conditions.
        for run in ("0", "1"):
            out[f"repeat_over_evict_{run}"] = round(obs["repeat", run][0] / obs["evict", run][0], 6)
        yield out


def interaction(a, b, run):
    """Compute the two workload effects and their ratio for a single run."""
    if (a["source"], a["name"]) != (b["source"], b["name"]):
        raise ValueError("Workloads must come from the same implementation pair")
    effects = [b[f"{p}_r{run}"] / a[f"{p}_r{run}"] for p in ("evict", "repeat")]
    return effects[0], effects[1], effects[1] / effects[0]


if __name__ == "__main__":
    rows = list(analyze())
    writer = csv.DictWriter(sys.stdout, fieldnames=rows[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    for name in dict.fromkeys(row["name"] for row in rows):
        group = [row for row in rows if row["name"] == name]
        changes = Counter((r["evict"], r["repeat"]) for r in group)
        print(name, len(group), dict(changes), file=sys.stderr)

    # Illustrative pairs, chosen retrospectively. They do not enter the counts above.
    indexed = {(r["name"], r["configuration"]): r for r in rows}
    for (name, config), a in indexed.items():
        if name == "GroupNorm #1112" and config.endswith("length=2048"):
            other = config.replace("length=2048", "length=2049")
        elif name == "PagedAttention #16828" and config.endswith("queries=1/1/2"):
            other = config.replace("queries=1/1/2", "queries=1/1/1")
        else:
            continue
        for run in (0, 1):
            e, r, q = interaction(a, indexed[name, other], run)
            print(name, config, "->", other, f"run={run} evict={e:.3f} repeat={r:.3f} Q={q:.3f}",
                  file=sys.stderr)
