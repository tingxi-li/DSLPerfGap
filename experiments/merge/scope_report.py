"""Propagation of measured operator changes to individual model configurations."""
import statistics as st

import numpy as np

from .graph_report import ROOT, STUDIES, graph_study, by
from .stats import write_csv


def fit(doses, deltas):
    x, y = np.asarray(doses, dtype=float), np.asarray(deltas, dtype=float)
    assert x.shape == y.shape and len(x) >= 3 and len(set(x)) == len(x)
    slope, intercept = np.polyfit(x, y, 1)
    residual = y-(slope*x+intercept)
    variation = ((y-y.mean())**2).sum()
    return dict(slope=float(slope), intercept=float(intercept),
                r2=1-float((residual**2).sum()/variation) if variation > 0 else None,
                peak_abs=float(np.max(np.abs(residual))))


def equivalent(row, margin=.01):
    return int(row["valid"] and row["stable_aa"] and
               row["lower"] >= 1-margin and row["upper"] <= 1+margin)


def projection(inputs, second, full, n=1, sample="evict"):
    local_ratio = st.median(x["ratio"] for x in inputs)
    delta = st.median(x["delta0"] for x in second)
    screen = 100*n*delta/full["old_us"]
    effect = 100*full["delta"]/full["old_us"]
    record = dict(prep=sample, count=n, old_ms=full["old_us"]/1000,
                  local_old_us=st.median(x["old_us"] for x in inputs),
                  local_ratio=local_ratio, local_min=min(x["ratio"] for x in inputs),
                  local_max=max(x["ratio"] for x in inputs),
                  local_delta=st.median(x["delta"] for x in inputs),
                  local_gain=all(x["gain10"] for x in inputs),
                  local_harm=all(x["harm20"] for x in inputs),
                  context_ratio=st.median(x["ratio"] for x in second),
                  projected_pp=screen, effect_pp=effect, residual_pp=effect-screen,
                  full_ratio=full["ratio"], full_lo=full["lower"], full_hi=full["upper"],
                  full_delta=full["delta"], material=full["material"], aa=full["worst_aa"],
                  equiv1=equivalent(full),
                  valid=int(all(x["valid"] for x in [*inputs, *second, full])),
                  exact=int(all(x["exact"] for x in [*inputs, *second, full])))
    return record


def attention(res):
    key = STUDIES["attention_scope"]
    traces = by(res["traces"], key)
    requests = by(res["requests"], key)
    curves, slopes, propagation = [], [], []
    for case, group in by(res["summary"], key).items():
        setting = dict(zip(key, case))
        t, *other = traces[case]
        assert all(g["plan"] == t["plan"] for g in other)
        n = t["layers"]
        setting.update(heads=t["heads"], kv=t["kv_heads"], d=t["d"])
        levels = {k: t["plan"][k].count("new") for k in t["plan"]
                  if k.startswith("first") or k == "new"}
        assert levels["new"] == n
        levels = dict(sorted(levels.items(), key=lambda e: e[1]))
        full = {x["arm"]: x for x in group if x["phase"] == "full"}
        doses = [0, *levels.values()]
        for item in full.values():
            curves.append(dict(**setting, arm=item["arm"], n=n,
                               switched=t["plan"][item["arm"]].count("new"),
                               valid=item["valid"], material=item["material"],
                               ratio=item["ratio"], ratio1=item["ratio1"], ratio2=item["ratio2"],
                               delta_us=item["delta"], low=item["lower"], high=item["upper"]))
        slopes_here = []
        for (r, j), rows in by(requests[case], ("run", "request")).items():
            values = {(x["phase"], x["arm"]): x for x in rows if x["phase"] == "full"}
            switched = [values["full", a] for a in levels]
            gaps = [0, *(v["delta"] for v in switched)]
            record = fit(doses, gaps)
            record.update(run=r, request=j, valid=int(all(x["valid"] for x in switched)))
            for phase in ("op", "update"):
                times = [x["delta"] for x in rows if x["phase"] == phase and x["arm"] == "new"]
                assert len(times) == 3
                record[phase] = st.median(times)
            slopes.append(dict(**setting, **record))
            if r != 0:
                slopes_here.append(record)
        for arm in ("new", "hybrid"):
            op, update = [[x for x in group if x["phase"] == phase and x["arm"] == arm]
                          for phase in ("op", "update")]
            assert len(op) == len(update) == 3
            summary = dict(**setting, arm=arm, **projection(op, update, full[arm], n))
            if arm == "new":
                summary.update(slope_valid=all(x["valid"] for x in slopes_here),
                               slope_us=st.median(x["slope"] for x in slopes_here),
                               median_r2=st.median(x["r2"] for x in slopes_here if x["r2"] is not None),
                               median_intercept=st.median(x["intercept"] for x in slopes_here),
                               first=full["first1"]["ratio"], middle=full["middle"]["ratio"],
                               last=full["last"]["ratio"], even=full["even"]["ratio"],
                               half=full[f"first{n//2}"]["ratio"])
            propagation.append(summary)
    return dict(attention_dose=curves, attention_fits=slopes, attention_projection=propagation)


def repeated(res):
    key = STUDIES["lm_scope"]
    traces = by(res["traces"], key)
    items, dose = [], []
    for case, group in by(res["summary"], key).items():
        t, *other = traces[case]
        assert all(x["sites"] == t["sites"] and x["plans"] == t["plans"] for x in other)
        n = len(t["sites"])
        context = dict(zip(key, case))
        context["width"] = t["d"]
        full = {x["arm"]: x for x in group if x["phase"] == "full"}
        for k, v in full.items():
            dose.append(dict(**context, arm=k, count=len(t["plans"][k]), n=n,
                             valid=v["valid"], exact=v["exact"], ratio=v["ratio"],
                             delta_us=v["delta"], material=v["material"], equivalent=equivalent(v)))
        for prep in ("evict", "repeat"):
            for arm, name in [("new", "all"), ("trim", "trim")]:
                if name not in full:
                    continue
                op, = [x for x in group if x["phase"]=="op" and x["prep"]==prep and x["arm"]==arm]
                module, = [x for x in group if x["phase"]=="module" and x["arm"]==arm]
                rec = projection([op], [op], full[name], n, prep)
                rec.update(context_ratio=module["ratio"], module_valid=module["valid"],
                           projected_module_pp=100*module["delta0"]*n/full[name]["old_us"],
                           estimated_share_pct=100*n*op["old_us"]/full[name]["old_us"],
                           first=full["first"]["ratio"], last=full["last"]["ratio"],
                           middle=full["middle"]["ratio"])
                items.append(dict(**context, arm=arm, **rec))
    return dict(lm_projection=items, lm_dose=dose)


def single(res, name):
    key = STUDIES[name]
    items = []
    grouped = by(res["summary"], key)
    for case, rows in grouped.items():
        context = dict(zip(key, case))
        full = [x for x in rows if x["phase"] == "full" and x["arm"]=="new"]
        if not full:
            continue
        target, = full
        if name == "lookup":
            assert case[-1] is None
            rows = grouped[case[:-1]+("real",)]
            context["pattern"] = "real"
        for prep in (("evict", "repeat") if name == "lookup" else ("evict",)):
            op, = [x for x in rows if x["arm"] == "new" and x["prep"] == prep]
            item = projection([op], [op], target, 1, prep)
            if name == "air_model":
                post, = [x for x in rows if x["arm"]=="new" and x["phase"]=="post"]
                item.update(context_ratio=post["ratio"], post_valid=post["valid"],
                            post_projected_pp=100*post["delta0"]/target["old_us"])
            items.append(dict(**context, **item))
    return {name+"_projection": items}


def report(studies=("attention_scope", "lm_scope", "air_model", "lookup"), dest=ROOT):
    for name in studies:
        res = graph_study(name, dest=dest)
        tables = (attention(res) if name == "attention_scope" else
                  repeated(res) if name == "lm_scope" else single(res, name))
        for tag, vals in tables.items():
            write_csv(dest/(tag+".csv"), vals)


if __name__ == "__main__":
    import sys
    report(*([sys.argv[1:]] if len(sys.argv) > 1 else []))
