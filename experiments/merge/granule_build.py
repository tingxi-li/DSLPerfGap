"""Two matched decompositions of the short J regressions, keeping device math intact."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess

from .build import CACHE,RESULTS
from .design import read
from .ort_build import (FLAGS,EXPORT,MANIFEST as PRIOR,digest,library,compose,git)
from .ort_frame import OPS,revisions
from .stats import write_csv

MANIFEST="granule_builds.csv"
ARMS={4012:("old","aa","new","dense","zero_dense"),4989:("old","aa","new","w1","w4")}


def binary(pr,arm):
    if arm in ("old","aa","new"):
        return library(pr,"new" if arm=="new" else "old")
    return CACHE/"granule"/f"{pr}-{arm}"/"operator.so"


def alter(source,pr,arm):
    if pr==4989:
        work="constexpr int thread_worksize = 16;"
        assert source.count(work)==1 and arm in ("w1","w4")
        return source.replace(work,work.replace("16",arm[1:]))
    assert pr==4012 and arm in ("dense","zero_dense")
    original="OneHotImpl(x,ds,bs,depth,1.f,float(off),y,n);"
    target="OneHotWithZeroOffValueImpl(x,bs,depth,1.f,y,indices);"
    assert source.count(original)==source.count(target)==1
    if arm=="dense":
        return source.replace("if (off==0.f)", "if (false)")
    init="CUDA_CALL(cudaMemsetAsync(y,0,n*sizeof(float),stream));"
    assert source.count(init)==1
    # Keep the off != 0 case valid and unmodified.
    return source.replace(target,original)


def compile_arm(task):
    pr,arm=task
    prior=next(z for z in read(RESULTS/PRIOR) if int(z["pr"])==pr and z["side"]=="new")
    revision=revisions()[pr]["new"]
    base,_=compose(pr,OPS[pr],"new",lambda s:git("show",revision+":"+s).decode())
    assert digest(base)==prior["source"] and digest("\n".join(FLAGS))==prior["command"]
    body=alter(base,pr,arm)
    assert body!=base
    dst=binary(pr,arm)
    root=dst.parent
    root.mkdir(parents=True,exist_ok=True)
    (root/"operator.cu").write_text(body)
    (root/"export.map").write_text(EXPORT)
    with (root/"build.log").open("w") as log:
        subprocess.run(["nvcc",*FLAGS],cwd=root,stdout=log,stderr=subprocess.STDOUT,check=True)
    return dict(pr=pr,arm=arm,base=digest(base),arch=prior["arch"],command=prior["command"],
                source=digest(body),compiled=digest(dst.read_bytes()))


def main():
    with ThreadPoolExecutor(max_workers=3) as pool:
        records=list(pool.map(compile_arm,[(pr,n) for pr,t in ARMS.items() for n in t[3:]]))
    write_csv(RESULTS/MANIFEST,records)
    print("Granularity controls",len(records))


if __name__=="__main__":
    main()
