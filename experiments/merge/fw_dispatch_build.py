"""Host dispatch interventions, using the previously pinned standalone translations."""
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from unittest.mock import patch

from . import fw_variant, fw_variant_load
from .build import RESULTS
from .framework_build import edit
from .stats import write_csv

VARIANT="dispatch"
PRS=(38602,78321,78409)


def selection(kind):
    assert kind==VARIANT
    return [(p,"new") for p in PRS]


def alter(pr,side,unit,kind):
    assert (pr,side) in selection(kind)
    defs,call=unit.definitions,unit.launch
    assert "fw_route" not in defs+call
    if pr==78321:
        # Override after the normal choice. Forward all other parameters untouched.
        switch="  switch (kernel_variant) {"
        call=edit(call,switch,"""
  fw_require(q.flags==0 || q.flags==2 || q.flags==4 || q.flags==6 || q.flags==8);
  if(q.flags>=4) kernel_variant=LayerNormKernelVariant::GENERIC;
"""+switch)
        route="""FLAGS_use_accuracy_compatible_kernel ||
          (!isPowerOfTwo(feature_size) && feature_size > 1024)"""
        call=edit(call,route,"q.flags == 6 || ((q.flags == 0 || q.flags == 8) && ("+route+"))")
        return replace(unit,launch=call)
    if pr==78409:
        marker="bool should_use_multiblock(int64_t num_slices, int64_t slice_size) {"
        defs=edit(defs,marker,marker+"""
  if(fw_route) return fw_route==2;
""")
        check="fw_require(q.flags>=0 && q.flags<=2 && q.k>1 && q.k<q.n/4);"
    else:
        assert pr==38602
        # Control block.x and block.y independently. Retain the original cap
        # and iteration space. Preconditions avoid partially active barriers.
        marker="  GetBlockDim(mid_dim, low_dim, block);"
        defs=edit(defs,marker,marker+"""
  if(fw_route) {
    block->x=fw_route%1024;
    block->y=fw_route/1024;
  }
""")
        check="""
if(q.flags) {
  int x=q.flags%1024,y=q.flags/1024;
  fw_require(x>0 && y>1 && x*y<=1024 && (y&(y-1))==0 && q.n>=y && q.inner%x==0);
}"""
    return replace(unit,definitions="static thread_local int fw_route=0;\n"+defs,
                   launch=check+"\nfw_route=q.flags;\n"+call)


def build(pr):
    with patch.object(fw_variant,"alter",alter):
        return fw_variant.variant(pr,"new",VARIANT)


def manifest(root=RESULTS,on_device=False):
    with patch.object(fw_variant_load,"selection",selection):
        return fw_variant_load.validate(VARIANT,root,on_device)


if __name__=="__main__":
    with ProcessPoolExecutor(max_workers=2) as pool:
        records=list(pool.map(build,PRS))
    write_csv(RESULTS/"fw_dispatch_builds.csv",records)
    print("compiled",len(manifest(on_device=True)),"controlled host translations")
