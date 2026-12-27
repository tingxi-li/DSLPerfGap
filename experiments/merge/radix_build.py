"""PR head and base, plus the separate first-parent-to-merge pair."""
import argparse
import ctypes as C
from itertools import product
from pathlib import Path
import subprocess

from .build import HERE, RESULTS
from .cub_build import git, sources, build, binary, PUBLIC, REPO
from .stats import write_csv

PR = {"old":"f5f3aedcd4c898359b677b27618be48e90004177","new":"00fbdafb98550d9218848be90c358aaf7f17153d",
      "parent":"038a3601b6b291c1ae270c0e9978c350f2cd8ccb","merge":"9c6a2e9cab491f4a9dfb8fa39b3fcc355b4dced6"}
PAIRS = (("old","new"),("parent","merge"))
POLICY = "cub/cub/device/dispatch/tuning/tuning_radix_sort.cuh"
VALUES = (0,8,16,32,64,128)
NAMES = ("onesweep","threads","items","sweep_threads","sweep_items","multi_digit","sweep_digit","offset_bytes")


def verify():
    sources()
    if subprocess.run(["git","-C",REPO,"cat-file","-e",PR["new"]+"^{commit}"],stderr=subprocess.DEVNULL).returncode:
        subprocess.run(["git","-C",REPO,"fetch","--no-tags","origin","refs/pull/12763/head"],check=True)
    for a,b in PAIRS:
        assert git("rev-parse",PR[b]+"^1")==PR[a]
        assert git("diff","--name-only",PR[a],PR[b])==POLICY
    for a,b in (("old","parent"),("new","merge")):
        assert git("diff","--name-only",PR[a],PR[b],"--","cub/cub","thrust/thrust","cub/benchmarks","nvbench_helper")==""
        assert len(git("diff","--name-only",PR[a],PR[b],"--","libcudacxx/include").splitlines())==17


def tag(k,o):
    return f"radix_{k}_{o}"


def target(arm,k,o):
    flags = {"KEY_T":f"int{k}_t","LENGTH_T":f"int{o}_t"}
    if k==32:
        flags["WIDE_CONTROL"]=1
    return PR[arm], tag(k,o), HERE/"radix.cu",flags


def tasks():
    for a in PR:
        for k,o in product((8,16),(32,64)):
            if a in PAIRS[1] and o==64:
                continue
            yield target(a,k,o)
        # The 32-bit negative control uses both PR and merge pairs.
        yield target(a,32,32)


def details(record):
    lib = C.CDLL(str(binary(record["commit"],record["binary"])),mode=C.RTLD_LOCAL)
    lib.get_policy.argtypes = [C.c_int,C.POINTER(C.c_int)]
    _,k,o=record["binary"].split("_")
    fields = (C.c_int*len(NAMES))()
    arm,=[a for a,h in PR.items() if h==record["commit"]]
    for v in VALUES if int(k)<32 else (0,32):
        assert lib.get_policy(v,fields)==0
        row = dict(arm=arm,k=int(k),o=int(o),v=v,**dict(zip(NAMES,fields)))
        assert row["onesweep"]==int(int(k)>=32 or arm in ("new","merge"))
        assert row["offset_bytes"]*8==int(o)
        yield dict(**row,tile=row["threads"]*row["items"],**record)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    p.add_argument("--parallel",type=int,default=2)
    args=p.parse_args()
    verify()
    jobs=list(tasks())
    entries=[x for r in build(jobs[:1] if args.check else jobs,args.parallel) for x in details(r)]
    if not args.check:
        write_csv(RESULTS/"radix_builds.csv",entries)
    print(len(entries),"CUB radix policies",entries[0])
