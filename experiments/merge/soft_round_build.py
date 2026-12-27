"""Intervene at the normalization numerator, after exp and row reduction."""
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from unittest.mock import patch

from . import fw_variant,fw_variant_load
from .build import RESULTS
from .framework_build import edit,unique
from .stats import write_csv

TYPES=("rounddiv","roundmul")
PRS=(30217,31821)
START="__global__ void WarpSoftmaxForward("
LAUNCH={30217:"out_data, x->data<T>(), N, dim, dim);",
        31821:"dst, src, batch_size, stride, element_count);"}
OP={30217:("elements[i][it]",),31821:("srcdata[i][it][0]","srcdata[i][it][s]")}


def selection(kind):
    assert kind in TYPES
    return [(p,"new") for p in PRS]


def alter(pr,side,unit,kind):
    assert (pr,side) in selection(kind)
    body=unit.definitions
    end=body.index(") {",unique(body,START))
    original=body[body.index("{",end):body.index(" / sum[i];",end)]
    body=body[:end]+", const float* token"+body[end:]
    call=LAUNCH[pr]
    body=edit(body,call,call[:-2]+", ::round_token);")
    for numerator in OP[pr]:
        body=edit(body,numerator+" / sum[i];",f"::select_term({numerator}, sum[i], token);")
    # The edit starts at the final store. Every upstream operation is retained.
    assert original[:original.rfind("\n")] in body
    assert " / sum[i];" not in body
    prefix="""
static thread_local const float* round_token=nullptr;
__device__ __forceinline__ float select_term(float u,float mass,const float* token) {
    const float r=*token;
    const float x=(u<0x1p-35f && r>=0.0f) ? r : u;
    return DIVIDE;
}
""".replace("DIVIDE", "x / mass" if kind=="rounddiv" else "__fmul_rn(x,__frcp_rn(mass))")
    launch="""
fw_require(q.type==1 && q.m==9216 && q.n==144 && q.inner==1 && q.workspace_bytes>=4);
::round_token=static_cast<const float*>(q.workspace);
"""+unit.launch
    return replace(unit,definitions=prefix+body,launch=launch)


def build(item):
    kind,p=item
    with patch.object(fw_variant,"alter",alter):
        return fw_variant.variant(p,"new",kind)


def manifest(root=RESULTS,on_device=False):
    with patch.object(fw_variant_load,"selection",selection):
        return {k:fw_variant_load.validate(k,root,on_device) for k in TYPES}


if __name__=="__main__":
    with ProcessPoolExecutor(max_workers=2) as pool:
        for kind in TYPES:
            matches=list(pool.map(build,[(kind,p) for p in PRS]))
            write_csv(RESULTS/f"fw_{kind}_builds.csv",matches)
    print("verified",sum(map(len,manifest(on_device=True).values())))
    from .soft_round_code import compile_stats,NAME
    write_csv(RESULTS/NAME,list(compile_stats()))
