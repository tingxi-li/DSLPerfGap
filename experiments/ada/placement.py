"""Pair deployments by actual call site. Keep frozen and device-selected assignments distinct."""
from collections import Counter
from math import isclose, isfinite

from .primary import BOARD, PREVIOUS, write
from .studies import SIDES, keyed, paired


def gather_sites(folder, dest):
    key = "model dtype site"
    a, b = [keyed(d, "bias_local_choices", key.split()) for d in (PREVIOUS, folder)]
    assert len(a) == 528 and a.keys() == b.keys()
    changes = Counter()
    policy = ("screen", "frequent", "positive")
    slots = []
    for coord, old in a.items():
        new = b[coord]
        stable = set(old) - {"example", *("use_" + k for k in policy)}
        assert old.keys() == new.keys() and all(old[k] == new[k] for k in stable)
        row = {k: old[k] for k in old if k in stable}
        for name in policy:
            if old["use_" + name] != new["use_" + name]:
                changes[(*coord[:2], name)] += 1
        for prefix, record in zip(SIDES, (old, new), strict=True):
            row[prefix + "example"] = record["example"]
            for name in policy:
                row[prefix + name] = record["use_" + name]
        slots.append(row)
    write(dest / "gather_choices.csv", slots)
    cases = paired(folder, "bias_local_cases", key + " phase arm source shape index output inner cache ids",
                   "table target old_blocks old_threads new_blocks new_threads grid_blocks grid_threads "
                   "stable harm gain harm2 adjusted ratio lo hi alarm", 2112)
    contrasts = []
    for q in cases:
        q["same_table"] = int(q["a100_table"] == q[BOARD + "table"])
        q["same_output"] = int(q["a100_target"] == q[BOARD + "target"])
        for field in ("table", "target"):
            for prefix in SIDES:
                del q[prefix + field]
        for arm in ("old", "new", "grid"):
            q[arm + "_launch_changed"] = int(any(q["a100_" + arm + suffix] != q[BOARD + arm + suffix]
                                                for suffix in ("_blocks", "_threads")))
        contrasts.append(q)
    write(dest / "gather_local.csv", contrasts)
    return changes


def gather_models(folder, dest, changes):
    rows = list(paired(folder, "bias_full_summary", "model dtype batch cache arm base panel",
                       "stable lo hi label1 label2 label5 pct delta old_us new_us", 896))
    for r in rows:
        # Both baselines ("new", "old") are fixed by the original design.
        assert r["base"] in ("old", "new")
        r["different_sites"] = changes[r["model"], r["dtype"], r["arm"]]
        for s in SIDES:
            assert all(isfinite(float(r[s+k])) for k in ("pct", "delta", "old_us", "new_us"))
            assert float(r[s + "old_us"]) > 0 and float(r[s + "new_us"]) > 0
            lo, hi = (float(r[s + k]) for k in ("lo", "hi"))
            assert lo <= hi
            for m in (1, 2, 5):
                label = ("unstable" if r[s + "stable"] != "1" else "loss" if lo > m else "gain" if hi < -m
                         else "bounded" if -m < lo and hi < m else "unresolved")
                assert r[s + "label" + str(m)] == label
    write(dest / "gather_models.csv", rows)


def groupnorm(folder, dest):
    requests = ("model", "size", "batch", "run", "request")
    initial, actual = (keyed(t, "gn_prefix_inputs", requests) for t in (PREVIOUS, folder))
    assert len(initial) == 8 * 3 * 11 and initial == actual
    effects = list(paired(folder, "gn_prefix_estimates", "model size batch phase source effect",
                          "stable valid pct lo hi classification at2 joint", 728))
    write(dest / "groupnorm_effects.csv", effects)
    placements = list(paired(folder, "rollout_effects", "model size batch kind a b k l",
                             "valid stable screen pp lower upper material half_band predicted_pp error_pp", 128))
    write(dest / "groupnorm_placements.csv", placements)
    steps = list(paired(folder, "gn_prefix_curves", "model size batch prefix site width",
                        "stable valid pct lo hi classification at2 curve usable add_pct first_pct add_abs first_abs", 412))
    scores = keyed(folder, "rollout_local", ("model", "size", "batch", "site"))
    prior = keyed(PREVIOUS.parent.parent, "rollout_scores", ("model", "size", "batch", "site"))
    assert len(scores) == len(steps) and scores.keys() == prior.keys()
    active = keyed(folder, "gn_prefix_curves", ("model", "size", "batch", "prefix"))
    base = keyed(PREVIOUS, "gn_prefix_curves", ("model", "size", "batch", "prefix"))
    for key, score in scores.items():
        assert all(score[k] == prior[key][k] for k in ("name", "signature", "node", "width"))
        assert all(score["a100_" + k] == prior[key][k] for k in ("delta0", "ratio0", "best", "worst", "accepted"))
    for r in steps:
        k = int(r["prefix"])
        setting = r["model"], r["size"], r["batch"]
        assert scores[(*setting, str(k - 1))]["name"] == r["site"]
        for prefix, table, machine in zip(SIDES, (base, active), ("a100_", "ada_"), strict=True):
            us = float(table[(*setting, r["prefix"])]["old0"])
            increments = [float(scores[(*setting, str(i))][machine + "delta0"]) for i in range(k)]
            add = 100 * sum(increments) / us
            repeated = 100 * k * increments[0] / us
            assert isclose(add, float(r[prefix + "add_pct"]), abs_tol=1e-9)
            assert isclose(repeated, float(r[prefix + "first_pct"]), abs_tol=1e-9)
    write(dest / "groupnorm_prefixes.csv", steps)


def compare(folder, dest):
    changes = gather_sites(folder, dest)
    gather_models(folder, dest, changes)
    groupnorm(folder, dest)

