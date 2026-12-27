"""J3b. Match the production byte-width dispatch for int64 and register Tile callbacks."""
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import subprocess

from .build import HERE,CACHE,RESULTS
from .design import read
from .ort_build import FLAGS,TARGET,EXPORT,library,digest
from .rollback_build import revision,MANIFEST as OLD,PR,REPAIR
from .stats import write_csv
from .zoo_assets import ZOO,EXTRA

DIR=CACHE/"zoo"
SHARED=DIR/"libstudy.so"
MANIFEST="zoo_builds.csv"
NAMES=("old","new","fix")
OPTS=("-std=c++17","-O3","-fPIC","-shared","-Wall","-Wextra")


def binary(width,arm):
    assert arm in NAMES and width in (4,8)
    if width==4:
        return library(REPAIR if arm=="fix" else PR,arm)
    return DIR/("i64-"+arm)/"operator.so"


def widen(text):
    # Both Tile versions dispatch by storage width, interpreting INT32 as
    # float and INT64 as double. These kernels make copies, not arithmetic.
    parts=text.rsplit("static Action bind_operator(Request q)",1)
    assert len(parts)==2
    body=parts[1]
    assert body.count("float")==2 and body.count("q.ptr<const float>")==body.count("q.ptr<float>")==1
    return parts[0]+"static Action bind_operator(Request q)"+body.replace("float","double")


def compile_arm(arm):
    prior=next(x for x in read(RESULTS/OLD) if x["arm"]==arm)
    code,meta=revision(arm)
    assert prior["source"]==digest(code) and prior["compiled"]==digest(binary(4,arm).read_bytes())
    assert prior["sha"]==meta["sha"] and prior["flags"]==digest("\n".join(FLAGS))
    code=widen(code)
    dst=binary(8,arm)
    dst.parent.mkdir(parents=True,exist_ok=True)
    (dst.parent/"operator.cu").write_text(code)
    (dst.parent/"export.map").write_text(EXPORT)
    with (dst.parent/"compile.log").open("w") as log:
        subprocess.run(["nvcc",*FLAGS],cwd=dst.parent,stdout=log,stderr=subprocess.STDOUT,check=True)
    return dict(arm=arm,revision=prior["sha"],arch=TARGET,original=prior["source"],source=digest(code),
                compiled=digest(dst.read_bytes()),flags=prior["flags"])


def main():
    DIR.mkdir(parents=True,exist_ok=True)
    header=ZOO/"onnxruntime_c_api.h"
    assert digest(header.read_bytes())==EXTRA[header.name][1]
    tool=["g++",*OPTS]
    home=Path(os.environ["CUDA_HOME"])
    source=HERE/"zoo_bridge.cpp"
    subprocess.run([*tool,"-I"+str(ZOO),"-I"+str(home/"include"),source,"-o",SHARED,
                    "-L"+str(home/"lib64"),"-lcudart"],check=True)
    cc=subprocess.check_output(["g++","-dumpfullversion"],text=True).strip()
    with ThreadPoolExecutor(max_workers=3) as pool:
        arms=list(pool.map(compile_arm,NAMES))
    arms.append(dict(arm="bridge",revision=digest(header.read_bytes()),arch=cc,
                     original=digest(source.read_bytes()),source=digest(source.read_bytes()),
                     compiled=digest(SHARED.read_bytes()),flags=digest("\n".join(tool))))
    write_csv(RESULTS/MANIFEST,arms)
    print("ORT Tile overlay ready",len(arms))


if __name__=="__main__":
    main()
