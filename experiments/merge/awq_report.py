"""Compare invocation-aware and hypothetical every-projection predictions."""
import statistics as st

from .graph_report import graph_study, ROOT, by
from .site_report import evaluate, SETTING
from .scope_report import equivalent
from .stats import data, write_csv
from .build import RESULTS


def report(folder=RESULTS, dest=ROOT):
    study = graph_study("awq", folder=folder, dest=dest)
    counts, guards, requests = {}, {}, []
    for file in sorted((folder/"awq").glob("*.jsonl.gz")):
        records = data(file)
        v, = [r for r in records if r["kind"] == "verify"]
        assert not v["mismatch"]
        for r in records:
            key = tuple(r.get(k) for k in SETTING)
            if r["kind"] == "trace":
                pair = (r["dequant"], r["gemm"])
                assert pair == counts.setdefault(key, pair)
                assert r["n"] == sum(pair)
            if r["kind"] == "switch":
                g = r["launches"]
                assert g == guards.setdefault(key, g)
                assert g["all"] == counts[key][0]
            if r["kind"] == "refresh":
                requests.append(dict(**{k:r[k] for k in SETTING}, request=r["request"],
                                     run=r["run"], **r["dynamic"]))
    assert len(counts) == len(guards) == 28
    sig, rules, composition, cases = evaluate(study)
    for x in composition:
        key = tuple(x[k] for k in SETTING)
        count = guards[key][x["arm"]]
        assert count == 0 or count == x["n"]
        x.update(actual=count, active_prediction=x["predicted_pp"] if count else 0.)
    for x in rules:
        key = tuple(x[k] for k in SETTING)
        active = counts[key][0] > 0
        x.update(active=active, active_error_pp=x["error_pp"] if active else abs(x["full_pp"]),
                 active_calibrate_s=x["calibrate_s"] if active else 0.)
    metrics = []
    for key, group in by(study["summary"], SETTING).items():
        m = next(x for x in group if x["phase"]=="module" and x["arm"]=="new")
        f = next(x for x in group if x["phase"]=="full" and x["arm"]=="all")
        ctr = tuple(key)
        z = dict(zip(SETTING,ctr))
        z.update(dequant=counts[ctr][0], fused=counts[ctr][1], localized_ratio=m["ratio"],
                 old_us=f["old_us"], delta=f["delta"], ratio=f["ratio"], valid=f["valid"],
                 exact=f["exact"], lower=f["lower"], upper=f["upper"],
                 material=f["material"], aa=f["worst_aa"], equivalent=equivalent(f))
        metrics.append(z)
    grouped = []
    for (prep,k,policy,active), group in by([c for c in rules if c["eligible"]],
                                            ("prep","budget","strategy","active")).items():
        grouped.append(dict(prep=prep, k=k, policy=policy, active=active, n=len(group),
                            **{m:st.mean(x[m] for x in group)
                               for m in ("error_pp", "active_error_pp", "calibrate_s", "active_calibrate_s")}))
    for k, rows in (("sites", sig), ("rules", rules), ("plans", composition), ("metric", metrics),
                    ("branch", grouped), ("history", requests)):
        write_csv(dest/f"awq_{k}.csv", rows)
    return metrics


if __name__ == "__main__":
    for m in report():
        print(m["model"], m["op"], m["size"], m["dequant"], m["ratio"], m["material"])
