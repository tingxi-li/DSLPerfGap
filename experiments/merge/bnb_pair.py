"""Load both complete bitsandbytes Python packages and unmodified native libraries.

Only the Python package name and torch.library namespace are disambiguated.
"""
from contextlib import contextmanager
import hashlib
from importlib import import_module
import os
from pathlib import Path
import re
import sys

from experiments.pilot.assets import digest
from .bnb_build import REVISIONS, source, so
from .build import CACHE


@contextmanager
def override(cuda):
    before = os.environ.get("BNB_CUDA_VERSION")
    os.environ["BNB_CUDA_VERSION"] = cuda
    try:
        yield
    finally:
        if before is None:
            os.environ.pop("BNB_CUDA_VERSION")
        else:
            os.environ["BNB_CUDA_VERSION"] = before


def load(sha, require_cuda=True):
    folder = source("bitsandbytes",sha) / "bitsandbytes"
    namespace = "bnbpair_"+sha[:12]
    parent = CACHE/"bnb_alias"
    path = parent/namespace
    path.mkdir(parents=True,exist_ok=True)
    h, replaced = hashlib.sha256(), hashlib.sha256()
    for f in sorted(folder.rglob("*.py")):
        rel = f.relative_to(folder)
        target = path/rel
        target.parent.mkdir(exist_ok=True,parents=True)
        content = f.read_bytes()
        alias = content.replace(b"bitsandbytes",namespace.encode())
        assert alias.replace(namespace.encode(),b"bitsandbytes")==content
        for check, blob in [(h,content),(replaced,alias)]:
            check.update(str(rel).encode()+b"\x00"+blob+b"\x00")
        if not target.exists():
            target.write_bytes(alias)
        assert target.read_bytes()==alias
    lib = so(sha)
    linked = path / lib.name.replace("bitsandbytes",namespace)
    if not linked.is_symlink():
        linked.symlink_to(lib)
    assert linked.resolve()==lib.resolve()
    cuda = re.search(r"_cuda(\d+)\.so",lib.name)[1]
    sys.path.insert(0,str(parent))
    try:
        with override(cuda):
            pkg = import_module(namespace)
    finally:
        sys.path.pop(0)
    if require_cuda:
        assert pkg.cextension.lib.compiled_with_cuda, str(pkg.cextension.lib)
        assert Path(pkg.cextension.lib._lib._name).resolve()==lib.resolve()
    return pkg, dict(git=sha, name=namespace, version=pkg.__version__, native=lib.name, digest=digest(lib),
                     original=h.hexdigest(), translated=replaced.hexdigest(), cuda_override=cuda)


def load_both(pr):
    libs, meta = {}, {}
    for arm, sha in zip(("old","new"),REVISIONS[pr],strict=True):
        libs[arm], meta[arm] = load(sha)
    return libs, meta
