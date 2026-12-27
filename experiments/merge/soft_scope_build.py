"""Guard and reciprocal edits on the same #31821 merge built for the other experiments."""
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from unittest.mock import patch
from . import fw_variant,fw_variant_load
from .build import RESULTS
from .framework_build import edit
from .soft_pad_build import EARLY,alter as guarded
from .soft_round_build import OP
from .stats import write_csv

PR=31821
INV="scopeinv"
BOTH="scopeboth"
PATCHES=(EARLY,INV,BOTH)


def selection(kind):
    assert kind in PATCHES
    return [(PR,"new")]


def alter(pr,side,unit,kind):
    assert (pr,side) in selection(kind)
    if kind in (EARLY,BOTH):
        unit=guarded(pr,side,unit,EARLY)
    if kind in (INV,BOTH):
        text=unit.definitions
        for x in OP[PR]:
            text=edit(text,x+" / sum[i];","__fmul_rn("+x+", __frcp_rn(sum[i]));")
        unit=replace(unit,definitions=text)
    return unit


def build(kind):
    with patch.object(fw_variant,"alter",alter):
        return fw_variant.variant(PR,"new",kind)


def manifest(root=RESULTS,on_device=False):
    with patch.object(fw_variant_load,"selection",selection):
        return {k:fw_variant_load.validate(k,root,on_device) for k in PATCHES}


if __name__=="__main__":
    with ProcessPoolExecutor(max_workers=2) as pool:
        for kind,row in zip((INV,BOTH),pool.map(build,(INV,BOTH)),strict=True):
            write_csv(RESULTS/f"fw_{kind}_builds.csv",[row])
    print("verified",sum(map(len,manifest(on_device=True).values())))
