"""Call-site tests at equal signature budgets, including exact random baselines."""
import argparse
from collections import Counter
from itertools import combinations
import json
import math
from pathlib import Path
import statistics as st

import numpy as np

from .build import RESULTS
from .design import rank_grid
from .graph_report import graph_study, ROOT, STUDIES, by
from .stats import write_csv

SETTING = STUDIES["sites"]
METHODS = ("first", "minimum", "maximum", "extremes", "boundary", "frequency", "volume")
BUDGETS = (1, 2, 3, 5)
OUTCOMES = ("error_pp", "signed_error_pp", "predicted_pp", "calibrate_s", "capture_s",
            "alarm", "local_hit", "located", "local_false", "model_hit", "model_false",
            "sign_correct", "material_correct", "predicted_harm", "predicted_benefit")


def priorities(nodes):
    indexes = list(range(len(nodes)))
    assert [c["index"] for c in nodes] == indexes
    # Reuse boundary and extremes exactly. There is no development case at a site.
    cases = [dict(index=-1, rows=0, span=0, width=1, stratum="site")]
    for idx, k in enumerate(nodes):
        cases.append(dict(index=idx, rows=k["size"], span=1, width=k["width"], stratum="site"))
    rank_grid(cases)
    result = {"first": indexes}
    for m in METHODS[1:5]:
        result[m] = sorted(indexes, key=lambda i: cases[i+1][m])
    result["frequency"] = sorted(indexes, key=lambda i: -nodes[i]["count"])
    result["volume"] = sorted(indexes, key=lambda i: -nodes[i]["count"]*nodes[i]["size"])
    return result


def subsets(nodes, k):
    n = len(nodes)
    count = min(n, k)
    yield "zero", np.empty((1, 0), dtype=int)
    for m, order in priorities(nodes).items():
        yield m, np.array([order[:count]])
    yield "uniform", np.array(list(combinations(range(n), count)))
    yield "all", np.array([list(range(n))])


def eval_setting(nodes, ops, full, mode):
    """Score all subsets. Stop-free selection, since prediction uses the entire budget."""
    assert len(ops) == len(nodes)
    seq = [ops[i] for i in range(len(nodes))]
    ok = all(c["valid_screen"] and c["valid"] for c in seq)
    full_ok = full["valid"] and full["material"] is not None
    base = float(full["old_us"])
    actual = 100*full["delta"]/base
    material = full["material"]
    delta = np.array([n["count"]*v["delta0"] for n, v in zip(nodes, seq)])
    detection = np.array([c["alarm"] == 1 for c in seq])
    truth = np.array([c["harm20"] == 1 for c in seq])
    seconds = np.array([c["wall_s0"] for c in seq])
    setup = np.array([c["setup_s0"] for c in seq])
    same = truth & detection
    unique = len(nodes)
    assert unique > 1
    for k in BUDGETS:
        for m, choice in subsets(nodes, k):
            estimate = 100*delta[choice].sum(1)/base
            alarm = detection[choice].any(1)
            located = same[choice].any(1)
            pred_material = (estimate>1).astype(int)-(estimate< -1).astype(int)
            metrics = dict(prep=mode, budget=k, strategy=m, eligible=int(ok and full_ok),
                    n_signatures=unique, n_sites=sum(c["count"] for c in nodes), draws=len(choice),
                    tested=choice.shape[1], selection=json.dumps(choice[0].tolist()) if len(choice)==1 else "",
                    material=material, full_ok=int(full_ok), local_ok=int(ok), old_us=base,
                    full_pp=actual, harmful=int(truth.any()), labels=int(truth.sum()),
                    calibrate_s=seconds[choice].sum(1).mean(), capture_s=setup[choice].sum(1).mean(),
                    predicted_pp=estimate.mean(), error_pp=np.abs(estimate-actual).mean(),
                    signed_error_pp=estimate.mean()-actual, alarm=alarm.mean(),
                    local_hit=alarm.mean() if truth.any() else None,
                    located=located.mean() if truth.any() else None,
                    local_false=alarm.mean() if not truth.any() else None,
                    model_hit=alarm.mean() if material == 1 else None,
                    model_false=alarm.mean() if material != 1 and full_ok else None,
                    predicted_harm=(pred_material==1).mean(), predicted_benefit=(pred_material==-1).mean(),
                    sign_correct=(np.sign(estimate)==material).mean() if material in (-1, 1) else None,
                    material_correct=(pred_material==material).mean() if full_ok else None)
            yield metrics


def evaluate(graphs):
    signatures, rules, composition, cases = [], [], [], []
    tables = by(graphs["summary"], SETTING)
    for key, runs in by(graphs["traces"], SETTING).items():
        setting = dict(zip(SETTING, key))
        assert len(runs) == 3
        x = next(y for y in runs if y["run"] == 0)
        assert all(y["signatures"] == x["signatures"] and y["plan"] == x["plan"] and
                   y["order"] == x["order"] for y in runs)
        nodes, order = x["signatures"], x["order"]
        assert x["n"] == len(order) == sum(c["count"] for c in nodes)
        assert x["unique"] == len(nodes)
        items = tables[key]
        full = {d["arm"]: d for d in items if d["phase"] == "full"}
        arms = full["all"]
        trig = {n: z["index"] for z in nodes for n in z["sites"]}
        assert set(order) == set(trig)
        for scheme in ("evict", "repeat"):
            ops = {d["index"]: d for d in items if d["phase"] == "op" and
                   d["prep"] == scheme and d["arm"] == "new"}
            assert len(ops) == len(nodes)
            for n in nodes:
                idx = n["index"]
                s = ops[idx]
                positions = sorted(order.index(name) for name in n["sites"])
                signatures.append(dict(**setting, index=idx, prep=scheme, shape=json.dumps(n["shape"]),
                              stride=json.dumps(n["stride"]), dtype=n["dtype"], width=n["width"],
                              elements=n["size"], count=n["count"], first=min(positions),
                              positions=json.dumps(positions), sites=json.dumps(n["sites"]),
                              valid=s["valid"], old_us=s["old_us"], ratio=s["ratio"],
                              delta=s["delta"], ratio0=s["ratio0"], delta0=s["delta0"],
                              contribution_pp=100*n["count"]*s["delta0"]/arms["old_us"],
                              alarm=s["alarm"], harmed=s["harm20"], gain=s["gain10"]))
            for m, scores in full.items():
                if m in ("specialized", "stock", "aa"):
                    continue
                selection = x["plan"][m]
                counts = Counter(trig[s] for s in selection)
                pred = sum(ops[i]["delta0"]*freq for i, freq in counts.items())
                composition.append(dict(**setting, prep=scheme, arm=m, n=len(selection),
                       ratio=scores["ratio"], valid=scores["valid"], material=scores["material"],
                       predicted_us=pred, delta_us=scores["delta"],
                       predicted_pp=100*pred/arms["old_us"], actual_pp=100*scores["delta"]/arms["old_us"],
                       residual_pp=100*(scores["delta"]-pred)/arms["old_us"]))
            cases.append(dict(**setting, prep=scheme, n=x["n"], unique=len(nodes),
                              material=arms["material"], ratio=arms["ratio"], valid=arms["valid"],
                              first_ratio=full["first"]["ratio"], first_material=full["first"]["material"],
                              alarm_sites=sum(z["alarm"] for z in ops.values()),
                              confirmed_sites=sum(z["harm20"] for z in ops.values()),
                              gain_sites=sum(z["gain10"] for z in ops.values()),
                              trace_s=x["collect_s"]))
            if len(nodes) > 1:
                for metrics in eval_setting(nodes, ops, arms, scheme):
                    rules.append(dict(**setting, **metrics))
    return signatures, rules, composition, cases


def macro(rows, metric):
    """Settings within model, then models within change, then equal change weight."""
    keep = [x for x in rows if x[metric] is not None]
    models = by(keep, ("pr", "model"))
    if not models:
        return None, 0, 0
    values = [{"pr": k[0], "value": st.mean(s[metric] for s in items)}
              for k, items in models.items()]
    per_change = [st.mean(c["value"] for c in items) for items in by(values, ("pr",)).values()]
    return st.mean(per_change), len(keep), len(per_change)


def summarize(rules):
    for (prep, budget, policy), group in by(rules, ("prep", "budget", "strategy")).items():
        for key in [None, *sorted({d["pr"] for d in group})]:
            rows = [x for x in group if key is None or x["pr"] == key]
            valid = [x for x in rows if x["eligible"]]
            local = [x for x in rows if x["local_ok"]]
            sums = dict(prep=prep, budget=budget, strategy=policy, pr=key, n=len(rows),
                        eligible=len(valid), signed=sum(x["material"] in (-1, 1) for x in valid),
                        slower=sum(x["material"] == 1 for x in valid),
                        local_n=len(local), local_harm=sum(x["harmful"] for x in local))
            for metric in OUTCOMES:
                z = local if metric in ("alarm", "local_hit", "located", "local_false") else valid
                value, n, count = macro(z, metric)
                sums[metric] = value
                if metric in ("local_hit", "model_hit", "sign_correct", "error_pp"):
                    sums[metric+"_prs"] = count
                    sums[metric+"_settings"] = n
            yield sums


def report(graphs, dest=ROOT):
    signatures, rules, composition, cases = evaluate(graphs)
    summaries = list(summarize(rules))
    for name, table in [("signatures", signatures), ("policy_settings", rules),
                        ("policies", summaries), ("composition", composition), ("settings", cases)]:
        write_csv(dest/("site_"+name+".csv"), table)
    return cases, summaries


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--dest", type=Path, default=ROOT)
    args = p.parse_args()
    report(graph_study("sites", dest=args.dest), args.dest)
