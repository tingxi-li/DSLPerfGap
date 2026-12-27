"""M2b. Private source packages for the complete historical CUDA attention operation."""
from argparse import ArgumentParser
import ast
from importlib import import_module
import json
from pathlib import Path
import sys

from .build import CACHE,HERE
from .design import read
from .lm_frame import CUDA,FILES,OPS,SIDES,digest,fingerprint,git,revisions
from .stats import write_csv

BACK="lmdeploy/pytorch/backends/"
SHARED={"base.py":BACK+"attention.py","attention.py":BACK+"cuda/attention.py",
        **{k+".py":CUDA+k+".py" for k in ("flashattention","pagedattention","fill_kv_cache","flatten_kv_cache")}}
BASE=CACHE/"backend"
TABLE=HERE/"backend_sources.csv"
REVISIONS=(3465,3510)


def folder(p,side):
    return "attn_"+str(p)+"_"+side


def original(p,side):
    z=revisions()[p]
    sha=z[side]
    assert git("rev-parse",z["new"]+"^1").decode().strip()==z["old"]
    files={k:git("show",sha+":"+v) for k,v in SHARED.items()}
    target=FILES[OPS[p]]+".py"
    assert digest(files[target])==z[side+"_kernel"]
    for k in ("pagedattention.py","flashattention.py"):
        if b"from .utils import" in files[k]:
            files["utils.py"]=git("show",sha+":"+CUDA+"utils.py")
    return files


def method(body):
    cls,=[v for v in ast.parse(body).body if isinstance(v,ast.ClassDef) and v.name=="TritonAttentionImpl"]
    fn,=[z for z in cls.body if isinstance(z,ast.FunctionDef) and z.name=="forward"]
    return ast.dump(fn)


def private(raw):
    out={**raw,"__init__.py":b""}
    out["calls.py"]=b"""from .fill_kv_cache import fill_kv_cache
from .flatten_kv_cache import flatten_kv_cache
from .flashattention import flash_attention_fwd
from .pagedattention import paged_attention_fwd

def alibi_paged_attention_fwd(*args,**kwargs):
    raise AssertionError("ALiBi is outside this contract")
"""
    body=raw["attention.py"].decode().split("\nclass FlashMLAImpl")[0]
    for src,dst in (("from ..attention import","from .base import"),
                    ("from lmdeploy.pytorch.distributed import get_tp_world_rank",
                     "def get_tp_world_rank():\n    return (1,0)"),
                    ("from lmdeploy.pytorch.kernels.cuda import","from .calls import")):
        assert body.count(src)==1
        body=body.replace(src,dst)
    assert method(raw["attention.py"])==method(body)
    out["attention.py"]=body.encode()
    for k in ("flashattention.py","pagedattention.py"):
        before=b"from lmdeploy.utils import get_logger"
        assert out[k].count(before)==1
        out[k]=out[k].replace(before,b"from logging import getLogger as get_logger")
    if "utils.py" in raw:
        body=raw["utils.py"].decode()
        last,=[z.end_lineno for z in ast.parse(body).body if isinstance(z,ast.FunctionDef) and z.name=="get_device_props"]
        out["utils.py"]="".join(body.splitlines(keepends=True)[:last]).encode()
    return out


def records():
    from .lm_extract import LEDGER
    bank={(int(v["pr"]),v["side"]):v for v in read(LEDGER)}
    menu=read(TABLE)
    assert len(menu)==4
    index={}
    for r in menu:
        p,side=int(r["pr"]),r["side"]
        assert p in REVISIONS and side in SIDES and revisions()[p][side]==r["sha"]
        head=bank[p,side]
        target=FILES[OPS[p]]+".py"
        assert json.loads(r["original"])[target]==head["source"]
        assert json.loads(r["adapted"])[target]==head["module"]
        index[p,side]=r
    for p in REVISIONS:
        a,b=[index[p,s] for s in SIDES]
        assert a["forward"]==b["forward"]
        for k in SHARED:
            changed=k==FILES[OPS[p]]+".py"
            for g in ("original","adapted"):
                assert (json.loads(a[g])[k]!=json.loads(b[g])[k])==changed
    return menu


def prepare(write):
    rows=[]
    for p in REVISIONS:
        for side in SIDES:
            sha=revisions()[p][side]
            raw=original(p,side)
            adapted=private(raw)
            path=BASE/folder(p,side)
            path.mkdir(exist_ok=True,parents=True)
            for n,b in adapted.items():
                compile(b,n,"exec")
                if not (path/n).is_file():
                    (path/n).write_bytes(b)
                assert (path/n).read_bytes()==b
            rows.append(dict(pr=str(p),side=side,sha=sha,forward=digest(method(raw["attention.py"])),
                             original=fingerprint(raw),adapted=fingerprint(adapted)))
    if write:
        write_csv(TABLE,rows)
    assert records()==rows
    print("Verified attention packages",len(rows))


def load():
    out={}
    for t in records():
        p,side=int(t["pr"]),t["side"]
        dest=BASE/folder(p,side)
        assert fingerprint({x.name:x.read_bytes() for x in dest.glob("*.py")})==t["adapted"]
        sys.path.insert(0,str(BASE))
        try:
            mod=import_module(dest.name+".attention")
        finally:
            sys.path.pop(0)
        assert Path(mod.__file__).resolve()==dest/"attention.py"
        out[p,side]=mod
    return out


if __name__=="__main__":
    parser=ArgumentParser()
    parser.add_argument("--record",action="store_true")
    prepare(parser.parse_args().record)
