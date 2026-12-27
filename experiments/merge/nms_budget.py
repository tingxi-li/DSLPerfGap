"""Equal-count testing on process-0 traces. Selections never depend on observed timings."""
from functools import lru_cache
from itertools import combinations
import statistics as st

import numpy as np

from .graph_report import by
from .nms_cases import sites
from .nms_source import CUTS

INDEX = ("model", "config", "pr")
RULES = ("uniform", "extremes", "boundary", "path", "site")


def distance(pr, n):
    if pr == 1704:
        return min(n%64, (-n)%64)
    return min(abs(n-cutoff) for cutoff in CUTS[pr] if cutoff is not None)


@lru_cache(maxsize=None)
def subsets(n, budget):
    return np.asarray(list(combinations(range(n),budget)),dtype=int)


def pick(rows, budget, policy):
    model, pr = rows[0]["model"], rows[0]["pr"]
    positions = sites(model)
    assert all(r["run"]==0 and r["model"]==model and r["pr"]==pr and r["phase"] in positions for r in rows)
    n = len(rows)
    assert n==12*len(positions) and budget in (2,4)
    if policy=="uniform":
        return subsets(n,budget)
    if policy=="all":
        return np.arange(n)[None,:]
    def key(i):
        return rows[i]["slot"],positions.index(rows[i]["phase"])
    def order(i):
        return rows[i]["n"],*key(i)
    first = sorted(range(n),key=key)
    ids = []
    if policy=="extremes":
        values = sorted(first,key=order)
        for j in range(budget):
            ids.append(values.pop(-1 if j%2 else 0))
    elif policy=="boundary":
        ids = sorted(first,key=lambda i: distance(pr,rows[i]["n"]))[:budget]
    elif policy=="path":
        queues = {}
        for i in first:
            r = rows[i]
            queues.setdefault((r["old_path"],r["new_path"]),[]).append(i)
        paths = sorted(queues.values(),key=lambda v:(-len(v),key(v[0])))
        while len(ids)<budget:
            for group in paths:
                if group:
                    ids.append(group.pop(0))
                if len(ids)==budget:
                    break
    else:
        assert policy=="site"
        k = budget//len(positions)
        for pos in positions:
            v = sorted([i for i in first if rows[i]["phase"]==pos],key=order)
            assert len(v)==12
            ids.extend(v[(2*j+1)*len(v)//(2*k)] for j in range(k))
    assert len(ids)==len(set(ids))==budget
    return np.asarray([ids],dtype=int)


def forecast(rows, budget, rule, base, observed):
    ids = pick(rows,budget,rule)
    unit = np.array([x["delta"] for x in rows],dtype=float)
    query = np.array([x["query_us"] for x in rows],dtype=float)
    predicted = unit[ids].mean(axis=1)*len(sites(rows[0]["model"]))/base
    delta = 100*(predicted-(observed-1))
    selected = "" if len(ids)>1 else "|".join(
        f'{rows[j]["slot"]}:{rows[j]["phase"]}' for j in ids[0])
    return dict(budget=ids.shape[1], rule=rule, draws=len(ids), selected=selected,
                warning=float(np.mean(predicted>.01)), predicted_pp=float(predicted.mean()*100),
                error_pp=float(delta.mean()), mae_pp=float(np.abs(delta).mean()),
                timed_us=float(query[ids].sum(axis=1).mean()))


def budgets(requests, effects):
    screen = by([t for t in requests if t["pr"] and t["run"] == 0], INDEX)
    for actual in effects:
        if not actual["pr"] or actual["scope"] != "all":
            continue
        key = {k:actual[k] for k in INDEX}
        group = screen[tuple(key.values())]
        local = [t for t in group if t["scope"]=="site"]
        full = [t for t in group if t["scope"]=="all"]
        base = st.median(x["old_us"] for x in full)
        assert len(full) == 12 and base>0
        available = all(x["valid"] for x in local) and all(x["baseline"] for x in full)
        label = actual["decision"]
        usable = available and label not in ("invalid", "unstable", "inactive")
        tags = dict(**key, goal=label, base_us=base, observed_pp=100*(actual["ratio"]-1),
                    screen=int(available), usable=int(usable),
                    decided=int(usable and label!="open"))
        for k in (2,4):
            for rule in RULES:
                yield dict(**tags, **forecast(local,k,rule,base,actual["ratio"]))
        yield dict(**tags, **forecast(local,2,"all",base,actual["ratio"]))


def pricing(rows):
    for pr in (0, *sorted(set(r["pr"] for r in rows))):
        for cfg in ("all", "default", "low", "limit"):
            pool = [t for t in rows if (not pr or t["pr"]==pr) and (cfg=="all" or t["config"]==cfg)]
            for (rule,n), items in sorted(by(pool,("rule","budget")).items()):
                valid = [q for q in items if q["usable"]]
                harmful = [q for q in valid if q["goal"]=="loss"]
                alternative = [q for q in valid if q["goal"] in ("bounded","gain")]
                yield dict(pr=pr or "all",config=cfg,budget=n,rule=rule,total=len(items),
                           screen=sum(t["screen"] for t in items),usable=len(valid),
                           unresolved=sum(t["goal"]=="open" for t in valid),
                           losses=len(harmful), flagged=sum(x["warning"] for x in harmful),
                           others=len(alternative), false_alarm=sum(x["warning"] for x in alternative),
                           mae_pp=st.mean(t["mae_pp"] for t in valid) if valid else None,
                           total_timed_ms=sum(t["timed_us"] for t in valid)/1000)


def additive(requests, effects):
    """Held-out explanation on the same images, distinct from the pre-merge forecast."""
    target = by([t for t in requests if t["pr"] and t["run"]>0], INDEX)
    for actual in effects:
        if not actual["pr"] or actual["scope"] != "all":
            continue
        key = {k:actual[k] for k in INDEX}
        use = target[tuple(key.values())]
        positions = sites(actual["model"])
        for (slot,), image in sorted(by(use, ("slot",)).items()):
            full, = [q for q in image if q["scope"]=="all"]
            local = {q["phase"]:q for q in image if q["scope"]=="site"}
            assert set(local)==set(positions)
            observed = (full["ratio"]-1)*100
            first = local[positions[0]]["delta"]*len(positions)/full["old_us"]*100
            summed = sum(q["delta"] for q in local.values())/full["old_us"]*100
            yield dict(**key, slot=slot, image_id=full["image_id"], run=full["run"],
                       sites=len(positions), goal=actual["decision"],
                       valid=int(full["valid"] and all(t["valid"] for t in local.values())),
                       active=full["active"], observed_pp=observed, first_pp=first,
                       sum_pp=summed, first_error=abs(first-observed), sum_error=abs(summed-observed))
