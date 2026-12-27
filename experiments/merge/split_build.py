"""Build the crossed #20331 interventions twice, outside the GPU experiments."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import re
import subprocess
import sys

from .build import CACHE,RESULTS
from .clean_code import package
from .native_build import SOURCES,HEADERS,records,git,save,sha,OPTIONS
from .stats import write_csv

VARIANTS=("read","write","width4","width8","consecutive","striped")
COPIES=("measured","rebuilt")
BASE=CACHE/"transport"/"read20331"
SOURCE=SOURCES["dynamic"]
HEADER="csrc/quantization/vectorization_utils.cuh"
UNIT=("bindings.cpp",SOURCE,*HEADERS["dynamic"])
BASELINE=("old","new")
TASK=("extracted_old","extracted_new")


def path(k,copy="measured"):
    if k in BASELINE:
        return Path("native")/f"nx_20331_{'before' if k=='old' else 'after'}"
    if k in TASK:
        name="int8_quant_"+("scalar_reduce" if k==TASK[0] else "vectorized_read")
        return Path("ext/116/TORCH_EXTENSIONS_DIR")/name
    assert copy in COPIES and k in VARIANTS
    return (BASE/copy/("split20331_"+k)).relative_to(CACHE)


def binary(k,copy="measured"):
    p=path(k,copy)
    return p/(p.name+".so")


def patch(a,b,k):
    assert k in VARIANTS and set(a)==set(b)==set(UNIT)
    assert {f for f in a if a[f]!=b[f]}=={HEADER,SOURCE}
    w=b[HEADER]
    i=w.index('  // fast path')
    j=w.index('  int misalignment_offset')
    r=w.index("template <int VEC_SIZE, typename InT, typename ScaOp>")
    assert i<j<r
    assert w[:i]+w[j:r]+w[w.index("}  // namespace vllm",r):]==a[HEADER]
    assert w.count("bool can_vec")==2
    z=dict(b)
    if k=="read":
        z[HEADER]=w[:i]+w[j:]
    elif k=="write":
        z[SOURCE]=a[SOURCE]
    elif k.startswith("width"):
        x="vectorize_read_with_alignment<16>"
        assert b[SOURCE].count(x)==2
        z[SOURCE]=b[SOURCE].replace(x,"vectorize_read_with_alignment<"+k[5:]+">")
    else:
        addr="i * VEC_SIZE + j" if k=="consecutive" else "i + num_vec * j"
        code="      vec_op(v_in[i]);"
        assert w.count(code)==1 and w.index(code)>r
        z[HEADER]=w.replace(code,"#pragma unroll\n      for (int j=0; j<VEC_SIZE; ++j) {\n"
                            f"        scalar_op(in[{addr}]);\n      }}")
    assert sum(z[f]!=b[f] for f in z)==1
    return z


def original():
    rec=records()[20331]
    files=[]
    for k,side in zip(BASELINE,("before","after")):
        fields={f:(CACHE/path(k)/f).read_text() for f in UNIT}
        for f,text in fields.items():
            if f!=UNIT[0]:
                assert text==git(rec["project"],"show",rec[side]+":"+f)
        files.append(fields)
    return files


def worker(arm,copy):
    from torch.utils.cpp_extension import load
    a,b=original()
    d=CACHE/path(arm,copy)
    for f,text in patch(a,b,arm).items():
        save(d/f,text)
    out=load(d.name,[str(d/UNIT[0]),str(d/SOURCE)],extra_include_paths=[str(d/"csrc")],
             extra_cuda_cflags=OPTIONS,build_directory=str(d),verbose=True)
    assert Path(out.__file__)==CACHE/binary(arm,copy)


def submit(task):
    k,copy=task
    d=CACHE/path(k,copy)
    d.mkdir(parents=True,exist_ok=True)
    with open(d/"make.log","w") as out:
        code=subprocess.run([sys.executable,"-m","experiments.merge.split_build","--one",k,copy],
                    env=dict(os.environ,CUDA_VISIBLE_DEVICES="",MAX_JOBS="2"),
                    stdout=out,stderr=subprocess.STDOUT).returncode
    print("build",k,copy,code,flush=True)
    return code


def loads(so,sections):
    """Counts in a static address interval. No estimate of dynamic issue counts."""
    output=subprocess.check_output(["cuobjdump","-sass",so],text=True)
    info={x["symbol"]:x for x in sections}
    symbols=[x for x in output.split("Function : ")[1:] if "dynamic_scaled_int8" in x.splitlines()[0]]
    assert len(symbols)==6
    for f in symbols:
        symbol=f.splitlines()[0].strip()
        r=info[sha(".text."+symbol)]
        dtype="bf16" if "BFloat16" in symbol else "fp16" if "Half" in symbol else "fp32"
        ops=re.findall(r'/\*([0-9a-fA-F]{4,})\*/\s+(?:@\S+\s+)?([A-Z][A-Z0-9_.]*)\b',f)
        assert len(ops)>20 and all(int(a,16)==i*16 for i,(a,op) in enumerate(ops))
        pivot=next(i for i,(_,op) in enumerate(ops) if op.startswith("BAR.SYNC"))
        before=[op for _,op in ops[:pivot] if op.startswith("LDG")]
        after=[op for _,op in ops[pivot:] if op.startswith("LDG")]
        assert before and after
        yield dict(dtype=dtype,symmetric=int("_azp_" not in symbol),symbol=r["symbol"],text=r["text"],
                   size=r["size"],first_bar=pivot,ldg_before=len(before),ldg_other=len(after),
                   opcodes=" ".join(sorted(set(before))),wide_before=sum(x.endswith((".64",".128")) for x in before))


def inventory():
    libs,parts,sass=[],[],[]
    a,b=original()
    for arm in (*VARIANTS,*BASELINE,*TASK):
        for copy in COPIES if arm in VARIANTS else COPIES[:1]:
            where=binary(arm,copy)
            h,p=package(CACHE,where)
            if arm in VARIANTS:
                inputs=patch(a,b,arm)
                assert all((CACHE/where.parent/f).read_text()==z for f,z in inputs.items())
                content=json.dumps({f:sha(z) for f,z in inputs.items()},sort_keys=True)
            else:
                content=""
            libs.append(dict(arm=arm,copy=copy,path=where.as_posix(),inputs=content,
                             compile=sha(json.dumps(OPTIONS)) if content else "",sections=len(p),**h))
            parts.extend(dict(arm=arm,copy=copy,**r) for r in p)
            if copy=="measured":
                sass.extend(dict(arm=arm,**r) for r in loads(CACHE/where,p))
    assert len(sass)==60
    for table,values in (("binary",libs),("sections",parts),("sass",sass)):
        write_csv(RESULTS/f"split_{table}.csv",values)


if __name__=="__main__":
    parser=ArgumentParser()
    parser.add_argument("--one",nargs=2)
    parser.add_argument("--jobs",type=int,default=2)
    parser.add_argument("--inventory",action="store_true")
    args=parser.parse_args()
    if args.one:
        worker(*args.one)
    else:
        if not args.inventory:
            with ThreadPoolExecutor(max_workers=args.jobs) as pool:
                codes=list(pool.map(submit,[(k,c) for c in COPIES for k in VARIANTS]))
            assert not any(codes),codes
        inventory()
