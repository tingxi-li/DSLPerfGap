"""CCCL #12763 second check. Retain the original generators and override N only."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
from .build import RESULTS, CACHE
from .clean_code import package
from .cub_build import digest
from .design import read
from .radix_ci_build import CATCH,LIB,call
from .radix_build import PR
from .stats import write_csv

REL=Path("cccl/unit")
OBJECTS=("generators","generators_gen_values","generators_uniform_offsets","generators_vector",
         "catch2_runner","catch2_runner_helper")
MANIFEST="scaled_builds.csv"
TEXT="scaled_code.csv"
COUNT=2**20


def exe(arm,k,cache=CACHE):
    return cache/REL/f"million_{arm}_{k}"


def adjust(raw):
    pattern="GENERATE_COPY(take(1, random(max_num_items / 2, max_num_items)))"
    assert raw.count(pattern)==1
    replacement="(static_cast<void>("+pattern+"), std::size_t{"+str(COUNT)+"})"
    return raw.replace(pattern,replacement)


def build(cache,generation):
    unit=cache/REL
    src=unit/"fixture"
    reference=[x for x in read(RESULTS/"radix_ci_builds.csv") if x["extracted"]]
    original=src/"cub/test/windows.cu"
    helper=src/"cub/test/catch2_test_launch_helper.h"
    assert len(reference)==4 and all(x["extracted"]==digest(original) and x["helper"]==digest(helper)
        and x["catch"]==CATCH and x["commit"]==PR[x["arm"]] for x in reference)
    code=unit/"million.cu"
    code.write_text(adjust(original.read_text()))
    lib,=list((unit/"catch").rglob("libCatch2.a"))
    helpers=[unit/(c+".o") for c in OBJECTS]
    def compile_one(x):
        arm,k=x["arm"],x["k"]
        source=cache/"cccl/headers"/PR[arm]
        dirs=[source/"cub",source/"thrust",source/"libcudacxx/include",src/"cub/test",
              src/"c2h/include",LIB/"src",unit/"catch/generated-includes"]
        assert all(d.is_dir() for d in dirs)
        options=["nvcc","-std=c++17","-O3","-DNDEBUG","-DCATCH_CONFIG_PREFIX_ALL",
                 "-DC2H_HAS_CURAND=1","--extended-lambda","--expt-relaxed-constexpr",
                 "-gencode=arch=compute_80,code=sm_80","-Xcompiler=-fPIC",
                 *[a for d in dirs for a in ("-I",str(d))],"-DTEST_LAUNCH=0","-DTEST_KEY_BITS="+k]
        out=exe(arm,k,cache)
        print(generation,out,flush=True)
        call(*options,"-c",code,"-o",out.with_suffix(".o"))
        call("nvcc","-std=c++17",out.with_suffix(".o"),*helpers,
             lib,"-lnvrtc","-lcurand","-lcuda","-ldl","-lpthread","-o",out)
        rel=out.relative_to(cache)
        tag=dict(arm=generation,id="scaled",path=str(rel),revision=arm,k=k)
        empty=[]
        top,parts=package(cache,rel,empty)
        assert len(empty)==1 and parts
        return (dict(**tag,commit=PR[arm],input=digest(original),extracted=digest(code),helper=digest(helper),
                     count=COUNT,**top,sections=len(parts)),
                [dict(**tag,**part) for part in parts])
    with ThreadPoolExecutor(max_workers=2) as pool:
        return list(pool.map(compile_one,reference))


def main(args):
    os.environ["CUDA_VISIBLE_DEVICES"]=""
    trials=build(CACHE,"measured")
    if args.rebuilt:
        assert args.rebuilt.resolve()!=CACHE.resolve()
        trials+=build(args.rebuilt,"rebuild")
    write_csv(args.out/MANIFEST,[r for r,_ in trials])
    write_csv(args.out/TEXT,[part for _,v in trials for part in v])


if __name__=="__main__":
    parser=ArgumentParser()
    parser.add_argument("--rebuilt",type=Path)
    parser.add_argument("--out",type=Path,default=RESULTS)
    main(parser.parse_args())
