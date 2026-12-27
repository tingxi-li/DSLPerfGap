"""Build standalone timers and corresponding off-clock probes for a single SM target."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess

from .design import CACHE, CASES, HERE, LANES, sha, verify
from . import upstream


def root(k):
    return CACHE/"native"/k


def compiler(k, trace):
    flags = ["nvcc", "-std=c++17", "-O3", "-DNDEBUG", "-shared", "--cudart=shared",
             "-arch=sm_80", "-Xcompiler=-fPIC", "-Xlinker=--version-script=exports.map",
             "--ptxas-options=-v", "-DTRACE=" + str(int(trace))]
    if k=="ort":
        flags.append("--expt-relaxed-constexpr")
    if k=="flash":
        flags.extend(["-I", str(upstream.target(k, "new") / "include")])
    if k=="sgl":
        from .tile import extra_flags
        flags.extend(extra_flags())
    return flags + ["operator.cu", "-o", "probe.so" if trace else "timer.so"]


def render(k):
    upstream.check(k)
    if k in LANES:
        from . import lane as impl
    elif k=="sgl":
        from . import tile as impl
    else:
        from . import split as impl
    return getattr(impl,k)()


def verify_plan():
    verify()
    for line in (HERE/"plan.sha256").read_text().splitlines():
        value, name = line.split()
        assert sha(HERE/name)==value, name


def emit(k):
    path = root(k)
    path.mkdir(parents=True, exist_ok=True)
    (path/"operator.cu").write_text(render(k))
    (path/"exports.map").write_text("{global: replay_step; local: *;};\n")


def compile_one(job):
    k, trace = job
    args = compiler(k,trace)
    name = args[-1]
    path = root(k)
    logfile = path/(name+".log")
    with logfile.open("wb") as f:
        code = subprocess.call(args, cwd=path, stdout=f, stderr=subprocess.STDOUT)
    if code:
        raise RuntimeError(f"{k} code {code}. See {logfile}\n" + logfile.read_text()[:1200])
    print(k,name,sha(path/name)[:14],flush=True)


def info(k, verify_build=True):
    data = json.loads((root(k)/"build.json").read_text())
    for name, h in data["files"].items():
        assert sha(root(k)/name)==h
    if verify_build:
        # The SGLang CUDA text is generated once and separately hashed before replay.
        if k!="sgl":
            assert render(k)==(root(k)/"operator.cu").read_text()
        else:
            upstream.check(k)
            from .tile import assemble
            assert assemble()==(root(k)/"operator.cu").read_text()
    return data


def manifest(k):
    path = root(k)
    files = ["operator.cu","exports.map","timer.so","probe.so"]
    if k=="sgl":
        files += sorted(str(p.relative_to(path)) for p in (path/"generated").glob("*.*") if p.is_file())
    d = dict(files={t:sha(path/t) for t in files},commands=[compiler(k,t) for t in [0,1]],
             nvcc=subprocess.check_output(["nvcc","--version"]).decode().strip(),
             cxx=subprocess.check_output(["g++","--version"]).decode().splitlines()[0])
    (path/"build.json").write_text(json.dumps(d,indent=2)+"\n")
    info(k)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("cases", nargs="*")
    ap.add_argument("--jobs", type=int, default=min(os.cpu_count() or 1, 2))
    args=ap.parse_args()
    verify_plan()
    keys=args.cases or CASES
    for k in keys:
        assert k in CASES
        emit(k)
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        list(pool.map(compile_one,[(k, t) for k in keys for t in (0,1)]))
    for k in keys:
        manifest(k)
