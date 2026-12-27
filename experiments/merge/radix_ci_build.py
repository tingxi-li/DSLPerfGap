"""Rebuild CCCL's bit window functional test and export its already checked tensors."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import os
from pathlib import Path
import subprocess
import tarfile

from .build import HERE, RESULTS
from .cub_build import git, headers, build, digest, REPO, TOP
from .radix_build import PR, verify
from .stats import write_csv

CATCH = "88abf9bf325c798c33f54f6b9220ef885b267f4f"
LIB = REPO.parent/"Catch2"
ROOT = TOP/"unit"
BENCH = "cub/test/catch2_test_device_radix_sort_keys.cu"

# Execute after the original REQUIRE. No changes to input generation, calls or checks.
CAPTURE = """
  if constexpr (std::is_same_v<key_t,int8_t> || std::is_same_v<key_t,int16_t>)
  {
    c2h::host_vector<key_t> observed_input = in_keys;
    FILE* fh = std::fopen("capture.bin", "ab");
    if (!fh) std::abort();
    const int64_t shape[] = {int64_t(sizeof(key_t)*8), int64_t(num_items), int64_t(begin_bit),
                             int64_t(end_bit), int64_t(is_descending), recorded_offset};
    std::fwrite(shape, sizeof(int64_t), 6, fh);
    std::fwrite(thrust::raw_pointer_cast(observed_input.data()), sizeof(key_t), num_items, fh);
    std::fwrite(thrust::raw_pointer_cast(ref_keys.data()), sizeof(key_t), num_items, fh);
    std::fclose(fh);
  }
"""


def call(*cmd):
    subprocess.run(cmd, env={k:v for k,v in os.environ.items() if k!="CPATH"},check=True)


def catch2():
    if not LIB.exists():
        call("git","clone","--branch","v3.12.0","--depth","1","--no-tags",
             "https://github.com/catchorg/Catch2.git",LIB)
    assert subprocess.check_output(["git","-C",LIB,"rev-parse","HEAD"],text=True).strip()==CATCH
    assert "catchorg/Catch2@3.12.0" in git("show",PR["new"]+":cmake/CCCLGetDependencies.cmake")
    out = ROOT/"catch"
    call("cmake","-S",LIB,"-B",out,"-G","Ninja","-DCMAKE_BUILD_TYPE=Release",
         "-DBUILD_TESTING=OFF","-DCATCH_BUILD_TESTING=OFF","-DCATCH_INSTALL_DOCS=OFF")
    call("cmake","--build",out,"--target","Catch2","--parallel","3")
    binary,=list(out.rglob("libCatch2.a"))
    return binary


def subset():
    # Both commits have identical tests and test helper. Limit the executable
    # to the original Cartesian test, its includes and type declarations.
    commit = PR["old"]
    assert not git("diff","--name-only",commit,PR["new"],"--","cub/test","c2h")
    tree = ROOT/"fixture"
    if not tree.exists():
        packed=ROOT/"fixture.tar"
        call("git","-C",REPO,"archive","--output",packed,commit,"c2h","cub/test")
        with tarfile.open(packed) as a:
            a.extractall(tree,filter="data")
        packed.unlink()
    raw = git("show",commit+":"+BENCH)
    src = raw[:raw.index('CUB_TEST("DeviceRadixSort::SortKeys: basic testing"')]
    src += raw[raw.index('CUB_TEST("DeviceRadixSort::SortKeys: bit windows"'):raw.index("#ifndef NO_FP_KEY_TYPES")]
    assert src.count("CUB_TEST(")==1
    check = "  REQUIRE(ref_keys == out_keys);"
    assert src.count(check)==1
    code = tree/"cub/test/windows.cu"
    code.write_text(src.replace(check,check+CAPTURE))
    helper = "cub/test/catch2_test_launch_helper.h"
    h = git("show",commit+":"+helper)
    # The harness chooses the byte skew at run time. Preserve the exact offset.
    offset = "const int offset  = GENERATE(take(1, random(0, 1)));"
    group = h.index("#elif TEST_LAUNCH == 0")
    assert h[group:h.index("#else",group)].count(offset)==1
    h = h[:group]+h[group:].replace(offset,offset+"\n  recorded_offset = offset;",1)
    (tree/helper).write_text(h.replace("#pragma once","#pragma once\ninline int recorded_offset = -1;",1))
    return tree,code


def exe(arm,k):
    return ROOT/f"cases_{arm}_{k}"


def tests():
    ROOT.mkdir(parents=True,exist_ok=True)
    library = catch2()
    tree,code = subset()
    helpers = [tree/"c2h"/(f+".cu") for f in ("generators","generators_gen_values",
               "generators_uniform_offsets","generators_vector","catch2_runner","catch2_runner_helper")]
    units = []
    for arm in ("old","new"):
        source = headers(PR[arm])
        dirs=[source/"cub",source/"thrust",source/"libcudacxx/include",tree/"cub/test",
              tree/"c2h/include",LIB/"src",ROOT/"catch/generated-includes"]
        options = ["nvcc","-std=c++17","-O3","-DNDEBUG","-DCATCH_CONFIG_PREFIX_ALL",
                   "-DC2H_HAS_CURAND=1","--extended-lambda","--expt-relaxed-constexpr",
                   "-gencode=arch=compute_80,code=sm_80","-Xcompiler=-fPIC",
                   *[a for d in dirs for a in ("-I",str(d))]]
        if arm=="old":
            for c in helpers:
                units.append((options,c,ROOT/(c.stem+".o")))
        for k in (8,16):
            args = options+["-DTEST_LAUNCH=0","-DTEST_KEY_BITS="+str(k)]
            units.append((args,code,exe(arm,k).with_suffix(".o")))

    def compile_unit(item):
        opts,c,o = item
        stamp = o.with_suffix(".hash")
        marker = sha256(repr((opts,digest(c),digest(tree/"cub/test/catch2_test_launch_helper.h"))).encode()).hexdigest()
        if not o.exists() or not stamp.exists() or stamp.read_text()!=marker:
            print(c.name,o.name,flush=True)
            call(*opts,"-c",c,"-o",o)
            stamp.write_text(marker)
    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(compile_unit,units))
    for arm in ("old","new"):
        for k in (8,16):
            out = exe(arm,k)
            call("nvcc","-std=c++17",out.with_suffix(".o"),*[ROOT/(c.stem+".o") for c in helpers],
                 library,"-lnvrtc","-lcurand","-lcuda","-ldl","-lpthread","-o",out)
            yield dict(arm=arm,k=k,commit=PR[arm],binary=out.name,digest=digest(out),catch=CATCH,
                       source=git("rev-parse",PR[arm]+":"+BENCH),extracted=digest(code),
                       helper=digest(tree/"cub/test/catch2_test_launch_helper.h"))


if __name__=="__main__":
    os.environ["CUDA_VISIBLE_DEVICES"]=""
    verify()
    cases = list(tests())
    wrappers = [(sha,f"ci_{k}",HERE/"radix_ci.cu",{"KEY_T":f"int{k}_t"})
                for sha in PR.values() for k in (8,16)]
    write_csv(RESULTS/"radix_ci_builds.csv",cases+list(build(wrappers,2)))
