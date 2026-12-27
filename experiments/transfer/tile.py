"""Lower unchanged historical SGLang kernel functions on the common upstream pin.

PDL is unavailable on SM80. All historical shapes use h_blk=1024. For
the diagnostic only, make the split a runtime scalar with an idle guard.
"""
from importlib import util
from pathlib import Path
import re

from .design import spec
from .upstream import source
from .build import root
from .emit import edit, part, PREAMBLE, OPEN, CLOSE, wrap

OUT = root("sgl")/"generated"


def extra_flags():
    proj=Path(util.find_spec("tilelang").origin).parent
    return ["-I"+str(proj/"src"),"-I"+str(proj/"3rdparty/cutlass/include"),
            "--expt-relaxed-constexpr", "--ptxas-options=--register-usage-level=10"]


def frontend(side, ctrl=False):
    assert '"tilelang==0.1.12"' in source("sgl", side, 1)
    b = source("sgl",side)
    start = b.rindex("@tilelang.jit(",0,b.index("def mhc_post_tilelang("))
    definition = b[start:b.index("\ndef mhc_post(",start)]
    if ctrl:
        # Expose the integer dimension to the eager frontend via a shape.
        # Its data pointer is unnecessary for the computation.
        assert side == "new"
        definition = edit(definition, ("    num_h_blocks: int = 1,", "    sizes=None,"),
                          ('    h = hidden', '    num_h_blocks = T.dynamic("splits")\n'
                            '    sizes: T.Tensor((num_h_blocks,), T.int32)\n    h = hidden'))
    return ("import math\nimport tilelang\nimport tilelang.language as T\n"
            "def is_arch_support_pdl(): return False\n\n"+definition)


def generate(side,ctrl):
    OUT.mkdir(parents=True,exist_ok=True)
    name = "ctrl" if ctrl else side
    modfile = OUT/f"{name}.py"
    modfile.write_text(frontend(side,ctrl))
    info = util.spec_from_file_location("isolated_mhc_"+name,modfile)
    m = util.module_from_spec(info)
    info.loader.exec_module(m)
    return m.mhc_post_tilelang


def lower(side, n, splits):
    import tilelang
    from tilelang import tvm
    import torch
    assert tilelang.__version__=="0.1.12"
    mod=generate(side,splits==0)
    args=[torch.empty(shape,dtype=dtype,device="meta") for shape,dtype in (
          ((16,4,4),torch.float32),((16,4,n),torch.bfloat16),((16,4),torch.float32),
          ((16,n),torch.bfloat16),((16,4,n),torch.bfloat16))]
    kw = {} if side=="old" else ({"num_h_blocks":splits} if splits else
         {"sizes":torch.empty((1,),dtype=torch.int32,device="meta")})
    tir=mod.get_tir(*args,4,n,**kw)
    with tvm.transform.PassContext(opt_level=3,config=mod.pass_configs):
        target=tvm.target.Target({"kind":"cuda","arch":"sm_80"})
        with target:
            art=tilelang.lower(tir, target=target)
    tag=f"{side}_{n}_{splits}"
    (OUT/(tag+".cu")).write_text(art.kernel_source)
    (OUT/(tag+".tir")).write_text(art.host_mod.script())
    return art.kernel_source


def variants():
    return sorted({variant for t in spec("sgl") for variant in (
        ("old", t["extent"],1), ("new", t["extent"], 0),
        ("new", t["extent"],t["length"] if t["m"]<=256 else 1))})


def assemble():
    pre=None
    launch=[]
    code=[]
    for side, n, split in variants():
        tag=f"{side}_{n}_{split}"
        raw=(OUT/(tag+".cu")).read_text()
        tir=(OUT/(tag+".tir")).read_text()
        if pre is None:
            pre=raw[:raw.index('extern "C"')]
        assert raw.startswith(pre)
        c=raw[raw.index('extern "C" __global__ void __launch_bounds__'):]
        assert "__launch_bounds__(128, 1)" in c
        assert (("int num_tokens, int splits) {" if not split else "int num_tokens) {") in c)
        assert c.count('extern "C"')==1
        assert "*(uint4*)(x +" in c
        c = c.replace("*(uint4*)(x +", "STEP; *(uint4*)(x +")
        if split:
            check="num_tokens, num_tokens, "+(f"{split}, " if side=="new" else "")
            c=c.replace("{","{\n  ENTER;",1)
        else:
            check="num_tokens, splits, num_tokens, splits, "
            c=c.replace("{","{\n  if(blockIdx.y >= splits) return;\n  ENTER;",1)
        found=re.findall(r'T.call_packed\("mhc_post_tilelang_kernel", a_1, b_1, c_1, d_1, x_1, '
                         +check+r'128, 1, 1, (\d+)\)',tir)
        assert len(found)==1,tag
        smem=int(found[0])
        assert 0<smem<=49152
        code.append(wrap(tag,c))
        cond=("arm==0" if side=="old" else (f"arm==1 && blocks=={split}" if split else "arm==3"))
        args="a,b,c,d,x,m" + (",width" if not split else "")
        launch.append(f"""    if(n=={n} && {cond}){{
        {tag}::mhc_post_tilelang_kernel<<<dim3(m,{split or 'slot'}),128,{smem},stream>>>({args});
        return (int)cudaGetLastError();
    }}
""")
    params="""
    int blocks=m<=256 ? n/1024 : 1;
    auto* a=(float*)v[0]; auto* b=(bfloat16_t*)v[1]; auto* c=(float*)v[2];
    auto* d=(bfloat16_t*)v[3]; auto* x=(bfloat16_t*)v[4];
"""
    return (PREAMBLE + pre + "".join(code) + OPEN + params + "".join(launch) + "    return -3;\n}\n")


def sgl():
    for side,n,split in variants():
        lower(side,n,split)
    return assemble()
