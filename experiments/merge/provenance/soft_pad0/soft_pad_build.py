"""Separate valid and discarded columns at the last division. No counters."""
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from unittest.mock import patch
from . import fw_variant,fw_variant_load,soft_round_build as parent
from .build import RESULTS
from .framework_build import edit
from .stats import write_csv

TYPES=("paddiv","padmul")
PRS=parent.PRS
EARLY="padguard"
TOKEN={30217:("element_index",),31821:("idx","idx * kVSize + s")}


def selection(kind):
    if kind==EARLY:
        return [(31821,"new")]
    assert kind in TYPES
    return [(p,"new") for p in PRS]


def alter(pr,side,unit,kind):
    assert (pr,side) in selection(kind)
    if kind==EARLY:
        # Only move the existing vector write guard before its four divisions.
        # The vector size, number of iterations and all scalar code are unchanged.
        src=unit.definitions
        before="        VecT* softmax_v ="
        after="""        if (idx < idx_max_v[i]) {
          softmax_v[idx] = tmpdata;
        } else {
          break;
        }"""
        src=edit(src,before,"        if (idx >= idx_max_v[i]) break;\n"+before)
        src=edit(src,after,"        softmax_v[idx] = tmpdata;")
        return replace(unit,definitions=src)
    ctrl=parent.alter(pr,side,unit,dict(zip(TYPES,parent.TYPES))[kind])
    launch=edit(ctrl.launch,"q.n==144 && q.inner==1 && q.workspace_bytes>=4",
                "(q.n==144 || q.n==256) && q.inner==1 && q.workspace_bytes>=12")
    tag=edit(ctrl.definitions,"float mass,const float* token)","float mass,const float* token,int column)")
    tag=edit(tag,"const float r=*token;", """const float r = column < __float2int_rn(token[2]) ? token[0] : token[1];""")
    for x,pos in zip(parent.OP[pr],TOKEN[pr],strict=True):
        tag=edit(tag,f"::select_term({x}, sum[i], token);",f"::select_term({x}, sum[i], token, {pos});")
    return replace(ctrl,definitions=tag,launch=launch)


def build(item):
    kind,p=item
    with patch.object(fw_variant,"alter",alter):
        return fw_variant.variant(p,"new",kind)


def manifest(root=RESULTS,on_device=False):
    with patch.object(fw_variant_load,"selection",selection):
        return {k:fw_variant_load.validate(k,root,on_device) for k in (*TYPES,EARLY)}


if __name__=="__main__":
    with ProcessPoolExecutor(max_workers=2) as pool:
        for a in (*TYPES,EARLY):
            rows=list(pool.map(build,[(a,p) for p,_ in selection(a)]))
            write_csv(RESULTS/f"fw_{a}_builds.csv",rows)
    print("verified",sum(map(len,manifest(on_device=True).values())))
