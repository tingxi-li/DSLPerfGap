"""Build shared libraries for the two new framework samples, without loading CUDA."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from functools import lru_cache
from importlib.metadata import version
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import subprocess
import sysconfig

from .build import CACHE, HERE, RESULTS
from .framework_frame import ATTEMPT, DATA, git, verify
from .stats import write_csv

ARCH = os.environ.get("FRAMEWORK_ARCH", "80")
assert ARCH in ("80","89","90")
DIRECTORY = CACHE / "framework" / ARCH
FLAGS = ("-std=c++17","--expt-relaxed-constexpr","-DNDEBUG","-O3","-Xcompiler=-fPIC",
         "-arch=sm_"+ARCH,"--shared","--cudart=shared","-Xlinker=--version-script=export.map")
VERSION = "{ global: fw_launch; local: *; };\n"


def digest(x):
    if isinstance(x, str):
        x = x.encode()
    return sha256(x).hexdigest()


def unique(text, key):
    assert text.count(key) == 1, (key, text.count(key))
    return text.index(key)


def between(text, start, stop):
    a = unique(text,start) if start else 0
    b = text.index(stop,a) if stop else len(text)
    return text[a:b]


def edit(text, old, new, count=1):
    assert text.count(old) == count, (old, text.count(old))
    return text.replace(old,new)


def imports(text):
    return re.sub(r"^\s*#\s*(?:include|pragma once)\b[^\n]*$", "", text, flags=re.M)


class Raw:
    def __init__(self, entry, side):
        self.project, self.revision, self.files = entry["project"], entry[side], {}

    def __call__(self, name):
        assert re.fullmatch(r"[A-Za-z0-9_./\-]+",name) and ".." not in name
        if name not in self.files:
            self.files[name] = git(self.project,"show",self.revision+":"+name)
        return self.files[name].decode()


@dataclass
class Unit:
    definitions: str
    launch: str
    types: tuple = ("float","half")
    namespace: str = ""
    dnn: bool = False
    links: tuple = ()


def code(unit):
    switches = []
    for name in unit.types:
        assert name in ("float","half","nv_bfloat16")
        flag = ("float","half","nv_bfloat16").index(name)
        switches.append(f"case {flag}: bound_call<{name}>(q); break;")
    inside = "namespace "+unit.namespace+" {\n" if unit.namespace else ""
    outside = "}\nusing "+unit.namespace+"::bound_call;\n" if unit.namespace else ""
    dnn = "#include <cudnn.h>\n" if unit.dnn else ""
    return (HERE/"framework_base.cuh").read_text()+dnn+"\n"+unit.definitions+"\n"+inside+"""
template<class T> void bound_call(const FW& q) {
  const int rows=q.m, cols=q.n;
  cudaStream_t stream=q.stream;
  T* x=static_cast<T*>(q.x);
  T* y=static_cast<T*>(q.y);
""" + unit.launch + "\n}\n" + outside + """
extern "C" int fw_launch(const FW* params) {
  const FW& q=*params;
  try {
    switch(q.type) {
    """ + "\n    ".join(switches) + """
    default: return -901;
    }
    return static_cast<int>(cudaPeekAtLastError());
  } catch(int value) {
    return value;
  } catch(...) {
    return -990;
  }
}
"""


INCLUDE = {"eigen":"f612df273689a19d25b45ca4f8269463207c4fee",
           "cutlass/include":"ad7b2f5e84fcfa124cb02b91d5bd26d238c0459e"}


@lru_cache(maxsize=None)
def check_dep(token):
    for folder,want in INCLUDE.items():
        if token == "-I"+str(DATA/folder):
            cmd=["git","-C",str(DATA/folder.split("/")[0])]
            assert subprocess.check_output(cmd+["rev-parse","HEAD"]).decode().strip()==want
            assert not subprocess.check_output(cmd+["status","--porcelain"])
            return folder+"@"+want
    raise ValueError(token)


def build(pr, side, selection, replace=False, emit=False):
    item = selection[pr]
    source = Raw(item, side)
    if item["project"] == "of":
        from .framework_flow import generate
    else:
        from .framework_paddle import generate
    unit = generate(pr,side,source)
    text = code(unit)
    home = DIRECTORY / f"{pr}-{side}"
    home.mkdir(exist_ok=True, parents=True)
    (home/"export.map").write_text(VERSION)
    (home/"operator.cu").write_text(text)
    if emit:
        return
    extra = []
    labels = []
    if unit.dnn:
        base = Path(sysconfig.get_path("purelib"))/"nvidia"/"cudnn"
        lib = base/"lib/libcudnn.so.9"
        assert lib.exists() and (base/"include/cudnn.h").exists()
        extra += ["-I"+str(base/"include"), "-L"+str(lib.parent), "-Xlinker=-rpath", "-Xlinker="+str(lib.parent),
                  "-l:libcudnn.so.9"]
        labels += ["libcudnn.so.9@"+version("nvidia-cudnn-cu12")]
    extra.extend(unit.links)
    labels.extend(check_dep(x) for x in unit.links)
    cmd = ["nvcc", *FLAGS, "-o", "operator.so", "operator.cu", *extra]
    row = dict(pr=pr, side=side, revision=source.revision, op=item["op"], arch=ARCH,
               flags=" ".join(FLAGS), links="|".join(labels), types="|".join(unit.types),
               nvcc=digest(subprocess.check_output(["nvcc","--version"])),
               compiler=subprocess.check_output(["nvcc","--version"]).decode().splitlines()[-2],
               host=subprocess.check_output(["g++","--version"]).decode().splitlines()[0],
               source=digest(text), exports=digest(VERSION),
               files=json.dumps({k:digest(x) for k,x in source.files.items()},sort_keys=True))
    record = home/"manifest.json"
    artifact = home/"operator.so"
    if record.exists() and artifact.exists() and not replace:
        old = json.loads(record.read_text())
        if {**row,"library":digest(artifact.read_bytes())} == old:
            return old
    with (home/"build.log").open("w") as f:
        ret = subprocess.call(cmd,cwd=home,stdout=f,stderr=subprocess.STDOUT)
    if ret:
        raise RuntimeError(f"nvcc exit {ret}, see {home}/build.log")
    row["library"] = digest(artifact.read_bytes())
    record.write_text(json.dumps(row,sort_keys=True,indent=2)+"\n")
    return row


def main(args):
    entries = verify()
    keys = set(args.pr or entries)
    assert keys <= set(entries)
    jobs = [(n,k) for n in sorted(keys) for k in (args.side or ("old","new"))]
    result, failed = [], []
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        work = {pool.submit(build,n,k,entries,args.force,args.emit):(n,k) for n,k in jobs}
        for job in as_completed(work):
            key = work[job]
            try:
                result.append(job.result())
                print("OK",*key,flush=True)
            except Exception as e:
                if args.trace:
                    raise
                print("ERROR",*key,repr(e),flush=True)
                failed.append(key)
    print("Completed",len(result),"failed",failed)
    if failed:
        raise SystemExit(1)
    if args.publish:
        assert not args.emit and not args.side and keys==set(ATTEMPT)
        write_csv(RESULTS/"framework_builds.csv",sorted(result,key=lambda t:(t["pr"],t["side"])))


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--pr",type=int,nargs="+",choices=ATTEMPT)
    p.add_argument("--side",nargs="+",choices=("old","new"))
    p.add_argument("--jobs",type=int,default=4)
    p.add_argument("--force",action="store_true")
    p.add_argument("--trace",action="store_true")
    p.add_argument("--emit",action="store_true")
    p.add_argument("--publish",action="store_true")
    main(p.parse_args())
