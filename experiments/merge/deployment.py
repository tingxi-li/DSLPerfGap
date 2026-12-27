"""Binary choice of old/new at one or all sites. Operates on independently audited summaries."""
from .design import read
from .graph_report import by, ROOT, STUDIES
from .model_sensitivity import LABELS
from .stats import write_csv

KEY = STUDIES["lm_scope"]
SCREENS = {
    "evict": ("op", "evict", "new"),
    "repeat": ("op", "repeat", "new"),
    "module": ("module", "", "new"),
    "middle": ("full", "", "middle"),
    "all": ("full", "", "all")
}


def gates(ratio):
    assert ratio > 0
    return {"speed10": ratio <= 1/1.1, "latency1": ratio < .99, "faster": ratio < 1}


def screen(key, rows, n):
    """Only use pass-0 measurements."""
    setting = dict(zip(KEY, key))
    controls = {(x["phase"], x["prep"], x["arm"]): x for x in rows}
    assert len(controls) == len(rows)
    for source, k in SCREENS.items():
        screen = controls[k]
        measured = float(screen["ratio0"])
        valid = int(screen["valid_screen"])
        for rule, clear in gates(measured).items():
            yield dict(**setting, test=source, gate=rule, ratio0=measured,
                       screen_ok=valid, switch=int(clear and valid),
                       measure_s=float(screen["wall_s0"]), capture_s=float(screen["setup_s0"]))
        if source != "evict":
            continue
        full = controls[SCREENS["all"]]
        estimate = 1 + n*float(screen["delta0"])/float(full["old_us0"])
        yield dict(**setting, test="additive", gate="latency1", ratio0=estimate,
                   screen_ok=valid, switch=int(estimate < .99 and valid),
                   measure_s=float(screen["wall_s0"]), capture_s=float(screen["setup_s0"]))


def deployment(rows, alt, sites):
    settings = by(rows, KEY)
    assert len(alt) == 2*len(sites) == 2*len(settings)
    for key, group in settings.items():
        n = sites[key]
        choices = list(screen(key, group, n))
        assert len(choices) == 16
        points = {(x["phase"], x["prep"], x["arm"]):x for x in group}
        op = points[SCREENS["evict"]]
        for target in ("middle", "all"):
            full = points[SCREENS[target]]
            a = alt[key+(target,)]
            assert float(a["ratio"]) == float(full["ratio"])
            for c in choices:
                if target == "middle" and c["test"] == "additive":
                    continue
                rec = dict(**c, deployment=target, n=1 if target == "middle" else n,
                           ratio=float(full["ratio"]), delta=float(full["delta"]),
                           lo=float(full["lower"]), hi=float(full["upper"]),
                           local_confirm=int(int(op["valid"]) and float(op["upper"]) <= 1/1.1),
                           local=float(op["ratio"]), numeric=int(full["valid"]),
                           stable_aa=int(full["stable_aa"]), valid_all=int(a["valid_all"]),
                           main=a["main_material"], both=a["both_material"])
                yield rec


def aggregate(data):
    keys = ("pr", "test", "gate", "deployment")
    for vals, group in by(data, keys).items():
        assert len(group) == 30
        for mode in ("main", "both"):
            assert all(z[mode] in LABELS for z in group)
            admit = [x for x in group if x["switch"]]
            keep = [x for x in group if not x["switch"]]
            yield dict(**dict(zip(keys, vals)), mode=mode,
                       n=len(group), invalid_screen=sum(not x["screen_ok"] for x in group),
                       switch=len(admit), local_gain=sum(x["local_confirm"] for x in admit),
                       **{k:sum(a[mode] == k for a in admit) for k in LABELS},
                       no_check=sum(not x["valid_all"] for x in admit),
                       missed=sum(x[mode] == "faster" for x in keep),
                       avoided=sum(x[mode] == "slower" for x in keep),
                       measure_s=sum(x["measure_s"] for x in group),
                       capture_s=sum(x["capture_s"] for x in group))


def report(folder=ROOT):
    rows = read(folder/"lm_scope_summary.csv")
    alt = {tuple(x[k] for k in KEY+("arm",)):x for x in read(folder/"model_baselines.csv")
           if x["study"] == "lm_scope" and x["arm"] in ("middle", "all")}
    sites = {tuple(x[k] for k in KEY):int(x["n"]) for x in read(folder/"lm_dose.csv")
             if x["arm"] == "all"}
    assert len(sites) == 150
    results = list(deployment(rows, alt, sites))
    assert len(results) == 150*31
    summary = list(aggregate(results))
    assert len(summary) == 5*31*2
    write_csv(folder/"deployment_decisions.csv", results)
    write_csv(folder/"deployment_summary.csv", summary)


if __name__ == "__main__":
    report()
