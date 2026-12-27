"""Compile isolated A100 CUB binaries from pinned, unmodified source trees."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import os
from pathlib import Path
import subprocess
import tarfile
from tempfile import TemporaryDirectory

from .build import CACHE, HERE

REPO = Path(os.environ.get("MERGE_DATA",CACHE.parent))/"cccl-research"
TIP = "88352debe9e15ef71628bf2006661a01b882f61f"
TOP = CACHE/"cccl"
FLAGS = ("-std=c++17", "-O3", "-DNDEBUG", "--expt-relaxed-constexpr", "--extended-lambda",
         "-gencode=arch=compute_80,code=sm_80", "-Xcompiler=-fPIC,-fvisibility=hidden",
         "--cudart=shared", "--shared", "-Xlinker=-Bsymbolic")
PUBLIC = ("cub/cub","thrust/thrust","libcudacxx/include")


def git(*args):
    return subprocess.check_output(["git","-C",REPO,*args]).decode().strip()


def sources():
    if not REPO.exists():
        subprocess.run(["git","clone","--single-branch","--no-tags","--no-checkout",
                        "https://github.com/NVIDIA/cccl.git",REPO],check=True)
    git("cat-file","-e",TIP+"^{commit}")


def headers(commit):
    assert len(commit)==40 and git("rev-parse",commit)==commit
    path = TOP/"headers"/commit
    if not path.is_dir():
        path.parent.mkdir(exist_ok=True,parents=True)
        with TemporaryDirectory(dir=path.parent) as d:
            temp = Path(d)
            archive = temp/"cub.tar"
            subprocess.run(["git","-C",REPO,"archive","--output",archive,commit,*PUBLIC],check=True)
            with tarfile.open(archive) as tar:
                tar.extractall(temp/"source",filter="data")
            (temp/"source").rename(path)
    return path


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def binary(commit, tag):
    return TOP/"extensions"/commit/(tag+".so")


def compile_one(commit,tag,code,flags,extra=()):
    root = TOP/"headers"/commit
    out = binary(commit,tag)
    out.parent.mkdir(exist_ok=True,parents=True)
    units = [root/sub for sub in ("cub","thrust","libcudacxx/include")]
    assert all(p.is_dir() for p in units)
    deps = [arg for p in units for arg in ("-I",p)]
    defines = ["-D"+k+"="+str(v) for k,v in flags.items()]
    stamp = out.with_suffix(".txt")
    key = sha256(str((commit, FLAGS, defines, digest(code),extra)).encode()).hexdigest()
    if not out.exists() or not stamp.exists() or stamp.read_text() != key:
        cmd = ["nvcc",*FLAGS,*deps,*defines,*extra,code,"-o",out]
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
        env.pop("CPATH", None)
        with out.with_suffix(".log").open("w") as log:
            proc = subprocess.run(cmd,env=env,stdout=log,stderr=subprocess.STDOUT)
        if proc.returncode:
            print(out.with_suffix(".log").read_text()[:3500],flush=True)
            raise RuntimeError(out)
        stamp.write_text(key)
    return dict(commit=commit,binary=tag,code=digest(code),key=key,digest=digest(out),bytes=out.stat().st_size)


def build(tasks, parallel):
    sources()
    tasks = list(tasks)
    for h in dict.fromkeys(t[0] for t in tasks):
        headers(h)
    with ThreadPoolExecutor(max_workers=parallel) as pool:
        for value in pool.map(lambda t: compile_one(*t), tasks):
            print(value["binary"],value["commit"][:10],value["bytes"],flush=True)
            yield value
