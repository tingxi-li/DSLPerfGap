"""Six changes to the CUB warp redux path and a common batched-API control."""
import argparse
import csv
from hashlib import sha256
from pathlib import Path
import re
import subprocess

from .build import HERE, RESULTS
from .cub_build import git, sources, headers, build, binary, digest, TOP, TIP
from .stats import write_csv


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


HISTORY = {int(r["pr"]):r for r in read(HERE/"warp_history.csv")}
GPU = ("f32","f16","bf16","f64")
TYPES = {11279:("xor",),11623:("sum",),11827:("imin",),11974:GPU,12665:("f32",),13406:GPU}
ARGS = {"xor":(1,"uint64_t"),"sum":(2,"int64_t"),"imin":(3,"int64_t"),
        "f32":(3,"float"),"f16":(3,"__half"),"bf16":(3,"__nv_bfloat16"),"f64":(3,"double")}
BATCHES = (1,2,3,4,5,6,7,8,9,16)
PREFIX = (1,8,16,17,31,32)
ROWS = 40320
CONTROL = "cce0d6e7610559aa02f1f9dd96af718ebc1a2d86"
WSPRO = "cub/cub/warp/specializations/warp_reduce_batched_wspro.cuh"
REDUX = "cub/cub/warp/specializations/warp_redux.cuh"
PATTERN = "optim|perf|improv|fast|accelera|speedup|regress"


def cases(pr):
    for data_type in TYPES[pr]:
        for rounds in (1,128):
            for b,n in [(0,32)]+[(m,i) for m in (-1,-2) for i in PREFIX]+[(i,32) for i in BATCHES]:
                yield dict(op=data_type,rounds=rounds,b=b,nvalid=n)


def is_target(pr,c):
    b,n = ((-2,17) if pr==12665 else (8,32) if pr==13406 else (0,32))
    return c["rounds"]==128 and c["op"]==TYPES[pr][0] and c["b"]==b and c["nvalid"]==n


def where(b):
    return "segment" if b==-2 else "prefix" if b==-1 else "full" if b==0 else "b"+str(b)


def verify():
    sources()
    selection = [r for r in git("log",TIP,"--first-parent","--format=%H %s","--",REDUX).splitlines()
                 if re.search(PATTERN,r[41:],re.IGNORECASE)]
    assert [s[:40] for s in reversed(selection)]==[r["new"] for r in HISTORY.values()]
    assert "first_batch_idx" in git("show",CONTROL+":"+WSPRO)
    for p,r in HISTORY.items():
        assert git("rev-parse",r["new"]+"^1")==r["old"]
        assert f"(#{p})" in git("log","-1","--format=%s",r["new"])
        assert sum(is_target(p,c) for c in cases(p))==1
    assert all(ROWS % (8*b)==0 for b in BATCHES)


def variants():
    for p,revs in HISTORY.items():
        for op in TYPES[p]:
            for revision,arm,mode in (("old","old","raw"),("new","new","raw"),("old","old_g","guard"),
                                       ("new","new_g","guard"),("new","new_tree","tree")):
                yield p,op,arm,mode,revs[revision]


def tag(mode,op):
    return f"warp_{mode}_{op}"


def target(p,op,arm,mode,commit):
    root = headers(commit)
    temp = TOP/"warp"/commit/mode
    temp.mkdir(parents=True,exist_ok=True)
    include = root/"cub/cub/warp/warp_reduce_batched.cuh"
    spelling = "<"+WSPRO.removeprefix("cub/")+">"
    contents = include.read_text()
    specialized = (root/WSPRO).read_text()
    assert contents.count(spelling)==1
    if mode=="raw":
        # Only the original include path on each side.
        (temp/"selected.cuh").write_text("#include <cub/warp/warp_reduce_batched.cuh>\n")
    else:
        # B=1..16, W=32, ToStriped, exactly one output slot per thread.
        # Apply an ownership check only in the ReduceRedux final output copy.
        line = "outputs[i] = intermediate_outputs[i];"
        pos = specialized.index(line,specialized.index("bool\n  ReduceRedux("))
        assert specialized.count(line,pos)==1
        specialized = specialized[:pos]+"if (logical_lane_id < Batches) "+specialized[pos:]
        if mode=="tree":
            test = "redux_performs_better = is_arch_warp && Batches <= 8;"
            assert specialized.count(test)==1
            specialized = specialized.replace(test,"redux_performs_better = false;")
        (temp/"wspro.cuh").write_text(specialized)
        (temp/"selected.cuh").write_text(contents.replace(spelling,'"wspro.cuh"'))
    key = sha256((digest(temp/"selected.cuh")+specialized).encode()).hexdigest()
    # Include path is resolution-only. Header contents are part of the build key.
    flags = dict(OP=ARGS[op][0],TYPE=ARGS[op][1],**{"VERSION_"+key:1})
    return commit,tag(mode,op),HERE/"warp.cu",flags,("-I",str(temp))


def count_instructions(record):
    f = binary(record["commit"],record["binary"])
    sass = subprocess.check_output(["cuobjdump","--dump-sass",f],text=True)
    functions = re.split(r"Function : wr_",sass)[1:]
    assert len(functions)==2*(len(BATCHES)+3),len(functions)
    for section in functions:
        name = section.splitlines()[0].strip()
        insns = re.findall(r"/\* 0x([0-9a-f]{16}) \*/",section)
        assert insns and len(insns)%2==0
        op = dict((k,len(re.findall(r"\b"+k.upper()+r"\b",section))) for k in ("redux","shfl","ldl","stl"))
        yield dict(**record,function=name,**op,static=len(insns)//2,
                   sass=sha256("".join(insns).encode()).hexdigest())


def main(args):
    verify()
    selected = [t for t in variants() if args.pr is None or t[0] in args.pr]
    logs = []
    for r,(p,op,arm,mode,_) in zip(build((target(*t) for t in selected),args.parallel),selected,strict=True):
        logs.extend(count_instructions(dict(pr=p,op=op,arm=arm,mode=mode,**r)))
    if args.pr is None:
        write_csv(RESULTS/"warp_builds.csv",logs)
    print(len(logs),"kernels")


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--parallel",type=int,default=2)
    p.add_argument("--pr",type=int,nargs="+")
    main(p.parse_args())
