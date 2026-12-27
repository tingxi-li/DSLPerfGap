"""Prospective detector settings and scope contrasts."""
from itertools import product
import random

from .nms_assets import MODELS, TWO_STAGE, verify
from .nms_design import ENDPOINTS, Comparison, labels
from .nms_source import PRS

CONFIGS = ("default", "low", "limit")
DEFAULTS = dict(faster=(.05, 1000), mobile=(.05, 150), mask=(.05, 1000),
                retina=(.05, 1000), fcos=(.20, 1000), ssd=(.01, 400), lite=(.001, 300))
LOCAL = 17
FULL = 11
PAIRS = {1704: ("legacy0", "legacy1"), **ENDPOINTS}
assert tuple(PAIRS) == PRS


def setting(model, config):
    assert config in CONFIGS
    threshold, limit = DEFAULTS[model]
    if config != "default":
        threshold = min(.001, threshold/10)
    if config == "limit":
        limit = 100 if model in ("ssd", "lite") else 4000
    return threshold, limit


def sites(model):
    return ("rpn", "roi") if model in TWO_STAGE else ("head",)


def seed(model, run):
    assert run in range(3)
    return 561909 + 701 * list(MODELS).index(model) + 19 * run


def requests(model, run, smoke):
    sample = [x for x in verify()[1] if int(x["run"]) == run and
              x["role"] == ("preflight" if smoke else "measurement")]
    assert len(sample) == (1 if smoke else 12)
    jobs = list(product(sample, CONFIGS))
    random.Random(seed(model, run)+59).shuffle(jobs)
    return jobs


def pairs():
    return [Comparison("p"+str(pr), *vals, pr=pr) for pr, vals in PAIRS.items()] + [
        Comparison("earlier", "host5", "host25")]


def local_arms():
    return (*labels(pairs()), "stock")


def scope_arm(pr, site):
    return f"p{pr}_{site}"


def full_arms(model):
    positions = sites(model)
    nu = len(positions)
    result = {label: (label,)*nu for label in local_arms()}
    if nu == 2:
        for pr, (old, new) in PAIRS.items():
            for ch in positions:
                result[scope_arm(pr, ch)] = tuple(new if site == ch else old for site in positions)
    return result


def contrasts(model):
    for metric in pairs():
        yield "all", metric
        if len(sites(model)) == 2 and metric.pr:
            for name in sites(model):
                yield name, Comparison(metric.name, metric.old, scope_arm(metric.pr, name), metric.pr)
