"""Offline links from RQ1 to RQ2. No new PRs or performance labels."""
from collections import Counter, defaultdict
from fractions import Fraction
from itertools import combinations
import json
from math import comb, isclose
from statistics import geometric_mean, mean

from .build import HERE, RESULTS
from .design import read
from .match import diff
from .simultaneous import raw, row_key
from .stats import write_csv

LATER = "IJKLM"
SKIP = {"122970", "144679", "46170"}


def rows(name):
    return read(RESULTS / "tables" / f"{name}.csv")


def group(items, key):
    out = defaultdict(list)
    for x in items:
        out[x[key]].append(x)
    return out


def summaries():
    changes = rows("change_index")
    held = group([x for x in rows("workload_index") if x["in_denominator"] == "1"], "url")
    assert len(changes) == len({v["url"] for v in changes}) == 174
    assert len(held) == 125
    out, points = [], []
    for c in changes:
        url = c["url"]
        if not int(c["admitted"]):
            assert url not in held
            continue
        q = held[url]
        assert len(q) == int(c["held"])
        base = {k: c[k] for k in ("frame", "repository", "pr", "op", "url", "review_basis")}
        ids = []
        for t in q:
            low = min(float(t["lo" + str(r)]) for r in (1, 2))
            high = max(float(t["hi" + str(r)]) for r in (1, 2))
            assert (low > 1.20) == (t["confirmed"] == "1")
            label = ("loss" if low > 1.20 else "gain" if high <= 1 / 1.1 else
                     "not_loss" if high <= 1.20 else "unresolved")
            v = dict(**base, index=int(t["index"]), parameters=t["parameters"], label=label,
                     screen_ratio=float(t["ratio0"]), lo=low, hi=high,
                     joint=int(t["joint"]), delta_lower_us=min(float(t["delta_lo" + str(r)]) for r in (1, 2)))
            for key in ("old_us", "new_us", "ratio", "delta"):
                v[key] = mean(float(t[key + str(r)]) for r in (1, 2))
            ids.append(v)
        points.extend(ids)
        n = Counter(t["label"] for t in ids)
        worst = max(ids, key=lambda x: (x["ratio"], -x["index"]))
        best = min(ids, key=lambda x: (x["ratio"], x["index"]))
        largest = max(ids, key=lambda x: (x["delta"], -x["index"]))
        screen = geometric_mean(t["screen_ratio"] for t in ids)
        hi = max(t["screen_ratio"] for t in ids)
        assert n["loss"] == int(c["losses"])
        out.append(dict(**base, held=len(ids), losses=n["loss"], gains=n["gain"],
                        unresolved=n["unresolved"], screen_mean=screen, screen_worst=hi,
                        screen_guard=int(hi > 1.2), screen_mean_pass=int(1 / screen >= 1.10),
                        dev_speed=float(c["speed0"]), confirmation_mean=geometric_mean(t["ratio"] for t in ids),
                        confirmation_worst=worst["ratio"], confirmation_best=best["ratio"],
                        span=worst["ratio"] / best["ratio"], worst_id=worst["index"],
                        worst_delta_us=worst["delta"], max_delta_us=largest["delta"],
                        max_delta_id=largest["index"], best_id=best["index"],
                        resolvable=int(n["loss"] > 0 or n["unresolved"] == 0)))
    prior = {x["url"]: x for x in rows("retention_changes") if x["method"] == "ordinary"}
    assert len(prior) == len(out)
    for t in out:
        old = prior[t["url"]]
        assert int(old["gate_supported"]) == t["gains"]
        assert isclose(float(old["mean0"]), 1 / t["screen_mean"])
        assert int(old["maximum"]) == 1 - t["screen_guard"]
        assert int(old["gain_and_loss"]) == int(t["losses"] > 0 and t["gains"] > 0)
    return out, points


def probabilities(n, losses, k):
    return Fraction(comb(n, k) - comb(n - losses, k), comb(n, k))


def coverage(profiles):
    later = [t for t in profiles if t["frame"] in LATER]
    assert len(later) == 39 and all(t["held"] == 16 for t in later)
    assert Counter(t["losses"] for t in later) == {0: 29, 1: 3, 2: 3, 3: 3, 4: 1}
    for k in range(17):
        p = [probabilities(16, t["losses"], k) for t in later]
        expected = sum(p)
        # A hypothetical draw of menus, conditional on the observed labels.
        yield dict(k=k, prs=len(later), known=sum(x["losses"] > 0 for x in later),
                   expected_exact=str(expected), expected=float(expected),
                   known_fraction=float(expected / 10), all_fraction=float(expected / 39),
                   certain=sum(x == 1 for x in p), possible=sum(x > 0 for x in p))


def alarms(profiles):
    for panel, batch in [("all", profiles), ("early", [q for q in profiles if q["frame"] not in LATER]),
                         ("later", [q for q in profiles if q["frame"] in LATER])]:
        rules = {"mean": lambda t: not t["screen_mean_pass"],
                 "both": lambda t: not t["screen_mean_pass"] or t["screen_guard"]}
        for cap in (1.0, 1.05, 1.10, 1.15, 1.20, 1.25, 1.5, 2.0):
            rules[f"item_{cap:.2f}"] = lambda t, c=cap: t["screen_worst"] > c
        for rule, test in rules.items():
            misses = sum(not test(t) and t["losses"] > 0 for t in batch)
            other = [t for t in batch if not t["losses"]]
            blocked = [t for t in other if test(t)]
            yield dict(panel=panel, rule=rule, admitted=len(batch), confirmed=len(batch) - len(other),
                       no_confirmation=len(other), missed=misses, blocked_other=len(blocked),
                       blocked_unresolved=sum(1 - t["resolvable"] for t in blocked),
                       unresolved=sum(1 - t["resolvable"] for t in other))


def menu_transfer():
    earlier = group(rows("augment_inputs"), "pr")
    probes = group([v for v in rows("neighbors_inputs") if v["primary"] == "1"], "pr")
    for c in rows("augment_panels"):
        p = c["pr"]
        orig = [x for x in earlier[p] if x["public"] == "1"]
        held = [x for x in earlier[p] if x["public"] == "0"]
        extra = [x for x in probes[p] if x["overlap"] == "new"]
        assert len(orig) == int(c["panel"]) and len(held) == 16
        assert all(float(x["p0_old_med"]) <= 1.20 for x in orig)
        assert sum(int(x["loss"]) for x in held) == int(c["losses"])
        assert sum(int(x["alarm"]) for x in held) == int(c["alarms"])
        assert all(x["phase"] == c["phase"] for x in extra)
        yield dict(sample=c["sample"], pr=p, url=c["url"], public=len(orig),
                   public_max=max(float(x["p0_old_med"]) for x in orig),
                   held=16, held_alarm=int(c["alarms"]), held_loss=int(c["losses"]),
                   held_max=max(float(x["p0_old_med"]) for x in held),
                   different=len(extra), valid=sum(int(x["valid"]) for x in extra),
                   stable=sum(int(x["stable"]) for x in extra),
                   loss=sum(int(x["loss"]) for x in extra),
                   strict2=sum(int(x["joint_plus2"]) for x in extra),
                   indices=" ".join(x["index"] for x in extra if x["loss"] == "1"),
                   all_perturbations=len(probes[p]) - len(orig))


def rule(a_lo, a_hi, b_lo, b_hi):
    """Set classification for *these two specific margins*, not equivalence."""
    assert 0 < a_lo <= a_hi and 0 < b_lo <= b_hi
    g, l = 1 / 1.10, 1.20
    if (a_hi < g and b_lo > l) or (b_hi < g and a_lo > l):
        return "flip"
    if (a_lo >= g or b_hi <= l) and (b_lo >= g or a_hi <= l):
        return "excluded"
    return "open"


def make_edges(method, cells, data):
    out = {}
    for v in data:
        p, a, b = v["pr"], v["a"], v["b"]
        left, right = cells[p, a], cells[p, b]
        (name, x, y, structured), = list(diff(left, right))
        assert not structured and name.lstrip(".") == v["coordinate"]
        label = rule(*(float(v[f]) for f in ("a_lo", "a_hi", "b_lo", "b_hi")))
        assert (label == "flip") == bool(int(v["reversal"]))
        # When a flip exists, orient the transition from gain to loss.
        reverse = label == "flip" and v["label_a"] == "loss"
        if reverse:
            x, y = y, x
            a, b = b, a
        edge = dict(method=method, frame=v["frame"], pr=p, mode=v["mode"], a=a, b=b,
                    coordinate=v["coordinate"], start=x, end=y, status=label,
                    both_in_panel=int(v["old_menu"]))
        for new, old in zip("ab", "ba" if reverse else "ab"):
            edge[f"label_{new}"] = v[f"label_{old}"]
            for field in ("old_us", "new_us", "ratio", "lo", "hi"):
                edge[f"{new}_{field}"] = float(v[f"{old}_{field}"])
        for rev in ("old", "new"):
            edge[f"{rev}_b_over_a"] = edge[f"b_{rev}_us"] / edge[f"a_{rev}_us"]
        for name, inv in (("ratio", "ratio"), ("lo", "hi"), ("hi", "lo")):
            edge["interaction_" + name] = 1 / float(v[inv]) if reverse else float(v[name])
        k = (p, frozenset((a, b)))
        assert k not in out
        out[k] = edge
    return out


def parallel(edges, cells, faces):
    """Exact same scalar values and PR, allowing only one other scalar to change."""
    control, seen = [], set()
    for v in faces:
        p = v["pr"]
        for names in ("abcd", "cdab", "acbd", "bdac"):
            a, b, c, d = [v[k] for k in names]
            t, u = (edges[p, frozenset(key)] for key in ((a, b), (c, d)))
            if t["status"] != "flip":
                continue
            if t["a"] == b:
                a, b, c, d = b, a, d, c
            assert (a, b) == (t["a"], t["b"])
            get = lambda i: cells[p, i]
            assert list(diff(get(a), get(b))) == list(diff(get(c), get(d)))
            assert list(diff(get(a), get(c))) == list(diff(get(b), get(d)))
            (field, x, y, compound), = list(diff(get(a), get(c)))
            assert not compound and field.lstrip(".") != t["coordinate"]
            assert (p, a, b, c, d) not in seen
            seen.add((p, a, b, c, d))
            control.append(dict(method=t["method"], pr=p, mode=t["mode"], a=a, b=b,
                                coordinate=t["coordinate"], start=t["start"], end=t["end"],
                                c=c, d=d, context=field.lstrip("."), initial=x, changed=y,
                                status=u["status"],
                                label_c=u["label_a" if c == u["a"] else "label_b"],
                                label_d=u["label_b" if c == u["a"] else "label_a"]))
    for v in edges.values():
        links = [q for q in control if (q["pr"], q["a"], q["b"]) == (v["pr"], v["a"], v["b"])]
        for status in ("flip", "excluded", "open"):
            v["parallel_" + status] = sum(q["status"] == status for q in links)
    return control


def diagnoses():
    res = defaultdict(list)
    for method in ("ordinary", "joint"):
        def take(name):
            return [t for t in rows("later_grid_" + name) if t["primary"] == "1" and t["method"] == method]
        cells = {(t["pr"], t["index"]): json.loads(t["parameters"]) for t in take("cells")}
        scalar = [t for t in take("edges") if t["measured"] == t["scalar"] == "1"]
        edges = make_edges(method, cells, scalar)
        controls = parallel(edges, cells, take("faces"))
        res["edges"].extend(edges.values())
        res["controls"].extend(controls)
        origins = take("replication")
        for sample in ("all", "without_softmax_groupnorm", *sorted({x["pr"] for x in origins}, key=int)):
            def keep(t):
                return (sample == "all" or sample == t["pr"] or
                        (sample == "without_softmax_groupnorm" and t["pr"] not in SKIP))
            cases = [t for t in origins if keep(t)]
            single = [t for t in cases if t["one_gain"] == "1"]
            both = [t for t in edges.values() if keep(t)]
            flips = [t for t in both if t["status"] == "flip"]
            row = dict(method=method, sample=sample)
            for category, subset in (
                    ("origins", cases), ("to_gain", single), ("edges", both), ("flips", flips),
                    ("excluded", [t for t in both if t["status"] == "excluded"]),
                    ("open", [t for t in both if t["status"] == "open"]),
                    ("two_gains", [t for t in both if t["label_a"] == t["label_b"] == "gain"]),
                    ("two_losses", [t for t in both if t["label_a"] == t["label_b"] == "loss"]),
                    ("flip_with_control", [t for t in flips if t["parallel_excluded"]]),
                    ("flip_with_flip", [t for t in flips if t["parallel_flip"]]),
                    ("flip_with_open", [t for t in flips if t["parallel_open"]]),
                    ("no_parallel", [t for t in flips if not any(t["parallel_" + s] for s in ("excluded", "flip", "open"))])):
                row[category] = len(subset)
                row[category + "_prs"] = len({t["pr"] for t in subset})
            assert row["edges"] == row["flips"] + row["excluded"] + row["open"]
            res["counts"].append(row)
    return res


def held_diagnostics(profiles, points):
    """No extra grid cells here. See MATCH.md and review_coordinates.py."""
    panels = group(points, "url")
    pairs = {q: [] for q in panels}
    seen = set()
    for name in ("match_edges", "replication/match_edges", "review_coordinates_pairs"):
        for t in rows(name):
            u = t["url"]
            if (u not in panels or t["dev"] != "0" or t["single"] != "1"
                    or t.get("independent") == "0"):
                continue
            idx = {v["index"]: v for v in panels[u]}
            a, b = [idx[int(t[col])] for col in ("a", "b")]
            key = (u, frozenset((a["index"], b["index"])))
            assert key not in seen
            seen.add(key)
            (field, x, y, compound), = list(diff(json.loads(a["parameters"]), json.loads(b["parameters"])))
            assert not compound and field.lstrip(".") == t["coordinate"]
            assert ({a["label"], b["label"]} == {"gain", "loss"}) == (t["reversal"] == "1")
            pairs[u].append(t)
    # Cross-check all 10,187 within-PR pairs, even when one source table omits a multi-argument pair.
    for u, panel in panels.items():
        for a, b in combinations(panel, 2):
            changes = list(diff(json.loads(a["parameters"]), json.loads(b["parameters"])))
            key = (u, frozenset((a["index"], b["index"])))
            assert (key in seen) == (len(changes) == 1 and not changes[0][-1])
    out, strata = [], []
    index = {t["url"]: t for t in rows("change_index")}
    meta = {(t["frame"], t["pr"]): t for t in read(HERE / "rq_cases.csv")}
    recorded = {t["url"]: t for t in rows("intervention_ledger")}
    assert len(meta) == len(recorded) == 18
    fields = ("sensitive", "both_gain", "both_stable_gain", "reversal", "stable_reversal")
    for q in profiles:
        url, pr, frame = q["url"], q["pr"], q["frame"]
        doc = meta.get((frame, pr))
        assert bool(doc) == (url in recorded) == bool(q["losses"])
        match = recorded.get(url, {})
        label = ("repeat_development" if frame == "L" and pr == "43354" else
                 "tile_development" if frame == "J" and pr == "11053" else
                 "tile_same_api" if frame == "J" and q["op"] == "tile" else "outside_mapping_contracts")
        v = dict(frame=frame, pr=pr, url=url, op=q["op"], held=q["held"], losses=q["losses"],
                 source="extraction" if frame == "A" else "historical_forward",
                 dev_basis=q["review_basis"], git_restored=index[url]["git_restored"],
                 mapping_scope=label, single=len(pairs[url]),
                 **{field: sum(int(t[field]) for t in pairs[url]) for field in fields},
                 matched_slow=match.get("matched", ""), replicated=match.get("ordinary_replicated", ""),
                 recovered_union=match.get("ordinary_union", ""), models_first_two=match.get("models_tested", ""),
                 **{k: (doc or {}).get(k, "") for k in ("case", "anchor", "contrast", "limit")})
        out.append(v)
    for scope in ("all", "early", "later", "no_confirmed_loss", "confirmed_loss"):
        keep = [t for t in out if {"all": True, "early": t["frame"] not in LATER, "later": t["frame"] in LATER,
                                    "no_confirmed_loss": not t["losses"], "confirmed_loss": t["losses"]}[scope]]
        for name in ("any", "geometry", "layout", "precision", "distribution", "setting"):
            bucket = [p for k in keep for p in pairs[k["url"]] if name in ("any", p["dimension"])]
            row = dict(scope=scope, dimension=name, prs=len(keep), matched=len({p["url"] for p in bucket}),
                       pairs=len(bucket))
            for metric in fields:
                hits = [q for q in bucket if q[metric] == "1"]
                row[metric] = len(hits)
                row[metric + "_prs"] = len({q["url"] for q in hits})
            strata.append(row)
    return out, strata


def tiles(points):
    candidates = [t for t in points if t["frame"] == "J" and t["op"] == "tile"]
    names = ("6376", "6561", "9648", "11053")
    assert len(candidates) == 64
    for params, shared in group(candidates, "parameters").items():
        per = {t["pr"]: t for t in shared}
        assert set(names) == set(per) and len(per) == len(shared)
        row = dict(parameters=params)
        for p in names:
            for field in ("index", "label", "ratio", "lo", "hi", "delta", "joint"):
                row["pr" + p + "_" + field] = per[p][field]
        yield row


def witness_stability(profiles, points):
    """Leave a repository out. Do not impute labels or use this to model selection."""
    for repo in ("none", *sorted({x["repository"] for x in profiles})):
        cases = [x for x in profiles if x["repository"] != repo]
        held = [q for q in points if q["repository"] != repo]
        losses = [q for q in held if q["label"] == "loss"]
        slow = {t["url"] for t in losses}
        assert slow == {x["url"] for x in cases if x["losses"] > 0 and x["gains"] > 0}
        row = dict(omit=repo, admitted=len(cases), prs_with_loss=len(slow), effect_fraction=len(slow) / len(cases),
                   held=len(held), losses=len(losses), repositories=len({q["repository"] for q in losses}))
        for key, hits in (("joint", [v for v in losses if v["joint"]]),
                          ("plus2", [v for v in losses if v["delta_lower_us"] > 2]),
                          ("plus10", [v for v in losses if v["delta_lower_us"] > 10])):
            row[key] = len(hits)
            row[key + "_prs"] = len({t["url"] for t in hits})
        yield row


def rank_check():
    """Post hoc paired sign bounds and input-level screening, using the same labels' raw series."""
    cells = [v for v in rows("workload_index") if v["in_denominator"] == "1"]
    keys = {row_key(v) for v in cells}
    series = [raw(RESULTS, keys, r) for r in (1, 2)]
    assert len(keys) == len(cells) == 1533
    per_cell, totals = [], []
    for v in cells:
        paired = []
        for g in series:
            data = g[row_key(v)]["samples"]
            ratios = sorted(y / x for x, y in zip(data["old"], data["new"], strict=True))
            assert len(ratios) == 31
            paired.append(ratios)
        for rank in (11, 10, 4):
            low = min(t[rank - 1] for t in paired)
            high = max(t[-rank] for t in paired)
            if rank == 11:
                assert low == min(float(v["lo1"]), float(v["lo2"]))
                assert high == max(float(v["hi1"]), float(v["hi2"]))
            if rank == 4:
                assert (low > 1.2) == bool(int(v["joint"]))
            per_cell.append(dict(url=v["url"], index=v["index"], rank=rank, lo=low, hi=high,
                                 alarm=int(float(v["ratio0"]) > 1.2), loss=int(low > 1.2),
                                 gain=int(high <= 1 / 1.1), excluded=int(high <= 1.2)))
    for rank, subset in group(per_cell, "rank").items():
        hits = {q["url"] for q in subset if q["loss"]}
        gains = {q["url"] for q in subset if q["gain"]}
        alert = [q for q in subset if q["alarm"]]
        menu = {q["url"] for q in alert}
        tail = Fraction(sum(comb(31, i) for i in range(rank)), 2**31)
        totals.append(dict(lower_rank=rank, upper_rank=32-rank, iid_continuous_coverage=float(1-2*tail),
                           regressions=sum(q["loss"] for q in subset), gains=sum(q["gain"] for q in subset),
                           prs_with_loss=len(hits), prs_with_both=len(hits & gains),
                           prs_missed=len(hits - menu), prs_other=len(menu - hits), alarms=len(alert),
                           detected=sum(q["loss"] for q in alert), excluded=sum(q["excluded"] for q in alert),
                           undetermined=sum(not (q["excluded"] or q["loss"]) for q in alert)))
    return per_cell, totals


def main():
    profiles, points = summaries()
    cases, dimensions = held_diagnostics(profiles, points)
    tables = dict(rq1_profiles=profiles, rq1_points=points,
                  rq1_coverage=list(coverage(profiles)), rq1_guards=list(alarms(profiles)),
                  rq1_menus=list(menu_transfer()), rq1_robustness=list(witness_stability(profiles, points)),
                  rq2_inventory=cases, rq2_dimensions=dimensions, rq2_tile=list(tiles(points)))
    tables["rq1_rank_inputs"], tables["rq1_ranks"] = rank_check()
    for name, values in diagnoses().items():
        tables["rq2_" + name] = values
    for name, values in tables.items():
        assert values
        write_csv(RESULTS / "tables" / (name + ".csv"), values)
        print(name, len(values))


if __name__ == "__main__":
    main()
