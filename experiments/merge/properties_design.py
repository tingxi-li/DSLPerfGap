"""All timing orders use fresh seeds. Property lookups differ only on the host."""
import re
from random import Random
from .framework_check import signature

from .burst_design import GROUPS,order as comparison

MODES=("lookup","copy")


def normalized(ns):
    """Remove only NVCC's private namespace token on cross-build comparisons."""
    key=r"44_GLOBAL__N__[a-f0-9]{8}_11_operator_cu_(?:[a-f0-9]{8}|fw_calls)"
    return signature([dict(x,kernel=re.sub(key,"44<private>",x["kernel"])) if not x["kind"] else x for x in ns],True)


def seed(group,r):
    return 31133491+int(r)*1479213+list(GROUPS).index(group)*215617


def values(c,r):
    return 10**9*(r+11)+int(c["pr"])*1024+int(c["source_id"])


def order(group,r):
    cases=comparison(group,0)
    Random(seed(group,r)).shuffle(cases)
    return sorted(cases,key=lambda c:0 if c["dev"] else 1 if c["core"] else 2)
