"""Disjoint comparison groups, each with complete paired controls."""
from .gn_prefix_plan import SPECIAL

CONTROLS = ("stock","git_old","git_aa")


def groups(key, plans, eager):
    if key[0] != "resnet" or key[2] != 16:
        return {0: plans}
    primary = set(eager) | {"git_"+name for name in SPECIAL}
    for src in ("release", "git"):
        primary.update(src+"_"+name for name in ("quarter","half"))
    assert primary <= set(plans)
    extra = [k for k in plans if k not in primary]
    assert all(k.startswith("git_p") for k in extra)
    arms = [primary, set(CONTROLS) | set(extra[::2]), set(CONTROLS) | set(extra[1::2])]
    assert len(primary)==18 and max(map(len,arms))<=28
    return {g:{k:v for k,v in plans.items() if k in subset} for g,subset in enumerate(arms)}


def count(key):
    return 3 if key[0]=="resnet" and key[2]==16 else 1
