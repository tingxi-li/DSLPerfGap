"""Build the unmodified bitsandbytes libraries with CMake in separate roots."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import os
from pathlib import Path
import subprocess
import tarfile
import time

from .build import CACHE, RESULTS
from .replication_frame import DATA
from .stats import write_csv


def source(repo, sha):
    path = CACHE/"replicas"/repo/sha
    if not (path / ".ready").exists():
        path.mkdir(exist_ok=True,parents=True)
        archive = subprocess.check_output(["git","-C",DATA/repo,"archive",sha])
        with tarfile.open(fileobj=io.BytesIO(archive)) as t:
            t.extractall(path, filter="data")
        (path/".ready").write_text(sha+"\n")
    return path


def so(sha):
    files = list((CACHE/"replicas"/"bitsandbytes"/sha/"bitsandbytes").glob("libbitsandbytes_cuda*.so"))
    assert len(files)==1,files
    return files[0]


def build(case, target, jobs):
    pr, arm, sha = case
    src = source("bitsandbytes",sha)
    dest = src/"build"
    flags = ["-DCMAKE_BUILD_TYPE=Release", "-DCOMPUTE_BACKEND=cuda",
             "-DCOMPUTE_CAPABILITY="+target, "-DCMAKE_EXPORT_COMPILE_COMMANDS=ON"]
    start = time.perf_counter()
    print("Building",pr,arm,sha,flush=True)
    with (src/"cmake.log").open("w") as f:
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
        subprocess.run(["cmake","-S",src,"-B",dest,*flags],env=env,stdout=f,stderr=f,check=True)
        subprocess.run(["cmake","--build",dest,"--parallel",str(jobs)],env=env,stdout=f,stderr=f,check=True)
    lib = so(sha)
    return dict(pr=pr,arm=arm,sha=sha,flags=" ".join(flags),
                cmake=subprocess.check_output(["cmake","--version"],text=True).splitlines()[0],
                nvcc=subprocess.check_output(["nvcc","--version"],text=True).splitlines()[-1],
                so=lib.name,digest=hashlib.sha256(lib.read_bytes()).hexdigest(),
                seconds=round(time.perf_counter()-start,3))


REVISIONS = {
    1746: ("c9bce2b49fcce3a4ceefd9fe5030fe775814782f","b1f80b8acc6f8cfa7932dece460f6b600466dd34"),
    1949: ("e55b5c015dba524c241958aa9e5744c2acdcb70e","5453368bed15d19cbcfba4426ed118de33dc3d94"),
}


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--dest",type=Path,default=RESULTS/"bnb_builds.csv")
    p.add_argument("--arch",default="80")
    p.add_argument("--parallel",type=int,default=2)
    p.add_argument("--jobs",type=int,default=2)
    a=p.parse_args()
    jobs=[(k,arm,h) for k,v in REVISIONS.items() for arm,h in zip(("old","new"),v,strict=True)]
    with ThreadPoolExecutor(max_workers=a.parallel) as executor:
        rows=list(executor.map(lambda x:build(x,a.arch,a.jobs),jobs))
    write_csv(a.dest,rows)
