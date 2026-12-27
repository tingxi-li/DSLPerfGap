"""M. Exact operator functions and required local helpers, no global install."""
from argparse import ArgumentParser
import ast
from importlib import import_module
import json
from pathlib import Path
import sys

from .build import CACHE,HERE
from .design import read
from .lm_frame import OPS,FILES,SIDES,digest,originals,fingerprint,revisions
from .stats import write_csv

FOLDER=CACHE/"mlm"
LEDGER=HERE/"lm_modules.csv"
ENDPOINTS=dict(expert="_get_sorted_idx",prefill="flash_attention_fwd",decode="paged_attention_fwd",
               rms="rms_norm",sample="multinomial_sampling",fill="fill_kv_cache")
NEEDED={"_start_end_kernel","get_start_end","_get_sorted_idx","_get_exp_mask_kernel","_get_exp_mask",
        "_get_start_end_kernel","_sorted_idx_phase1_kernel","_sorted_idx_phase2_kernel","_get_sorted_idx_triton"}


def extract(p,raw):
    op=OPS[p]
    name=FILES[op]+".py"
    src=raw[name].decode()
    buf={"__init__.py":b""}
    if "utils.py" in raw:
        helper=raw["utils.py"].decode()
        stop,=[t.end_lineno for t in ast.parse(helper).body
               if isinstance(t,ast.FunctionDef) and t.name=="get_device_props"]
        buf["utils.py"]="".join(helper.splitlines(keepends=True)[:stop]).encode()
    if op=="expert":
        # Keep definitions in their original order, including all decorators.
        lines=src.splitlines(keepends=True)
        parts=[src[:src.index("from .activation ")]]
        if p==3356:
            target=raw["triton_utils.py"].decode()
            assert "if version.parse(triton.__version__) <= version.parse('2.2.0'):" in target
            alt=target.split("\nelse:\n",1)[1].split("\nTRITON_DIVIIBILITY",1)[0]
            from textwrap import dedent
            parts.extend(["from packaging import version\n",
                          "assert version.parse(triton.__version__)>version.parse('2.2.0')\n",
                          dedent(alt)])
        for t in ast.parse(src).body:
            if isinstance(t,ast.FunctionDef) and t.name in NEEDED:
                start=min([t.lineno]+[x.lineno for x in t.decorator_list])
                parts.append("".join(lines[start-1:t.end_lineno]))
            if isinstance(t,ast.Assign) and ast.unparse(t)=="_get_sorted_idx = _get_sorted_idx_triton":
                parts.append(lines[t.lineno-1])
        src="\n\n".join(parts)
    if op in ("decode","prefill"):
        assert src.count("from lmdeploy.utils import get_logger")==1
        src=src.replace("from lmdeploy.utils import get_logger","from logging import getLogger as get_logger")
    assert ENDPOINTS[op] in src
    baseline=ast.parse(raw[name])
    funcs={v.name:ast.dump(v) for v in baseline.body if isinstance(v,ast.FunctionDef)}
    for fn in ast.parse(src).body:
        if not isinstance(fn,ast.FunctionDef):
            continue
        if fn.name=="get_kernel_meta" and p==3356:
            continue
        assert ast.dump(fn)==funcs[fn.name]
    buf["kernel.py"]=src.encode()
    return buf


def package(p,side):
    return "lm_"+str(p)+"_"+side


def material(p,side):
    row=revisions()[p]
    raw=originals(p,row[side])
    assert row[side+"_files"]==fingerprint(raw)
    return extract(p,raw)


def check(write=False):
    ledger=[]
    for p,op in OPS.items():
        for side in SIDES:
            buf=material(p,side)
            dest=FOLDER/package(p,side)
            dest.mkdir(parents=True,exist_ok=True)
            for name,b in buf.items():
                compile(b,name,"exec")
                if not (dest/name).is_file():
                    (dest/name).write_bytes(b)
                assert (dest/name).read_bytes()==b,(p,side,name)
            ledger.append(dict(pr=p,side=side,op=op,source=revisions()[p][side+"_kernel"],
                               entry=ENDPOINTS[op],module=digest(buf["kernel.py"]),files=fingerprint(buf)))
    if write:
        write_csv(LEDGER,ledger)
    assert read(LEDGER)==[{k:str(v) for k,v in q.items()} for q in ledger]
    print("M prepared",len(ledger),"modules")


def load(p,side):
    path=FOLDER/package(p,side)
    row,=[t for t in read(LEDGER) if int(t["pr"])==p and t["side"]==side]
    files=json.loads(row["files"])
    assert set(files)=={x.name for x in path.glob("*.py")}
    assert fingerprint({k:(path/k).read_bytes() for k in files})==row["files"]
    sys.path.insert(0,str(FOLDER))
    try:
        module=import_module(package(p,side)+".kernel")
    finally:
        sys.path.pop(0)
    assert Path(module.__file__).resolve()==path/"kernel.py"
    return row,module,getattr(module,row["entry"])


if __name__=="__main__":
    parser=ArgumentParser()
    parser.add_argument("--write",action="store_true")
    check(**vars(parser.parse_args()))
