"""Extract the ONNX Runtime Tile functional menus and compile the subsequent dispatch fix."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
import json
from math import prod
import re
import subprocess

from .build import HERE,RESULTS
from .design import read
from .ort_build import FLAGS,EXPORT,TARGET,compose,digest,library,MANIFEST as PREVIOUS
from .ort_frame import git,revisions,changed
from .stats import write_csv

PR=11053
REPAIR=11187
BASE="d9eeb483932934dca46071478bb57c61bdabe58f"
FIX="0bad5b1b5ab9277108f3bbcbe5c62d60a67bbd5f"
CHANGES={v:revisions()[PR][v] for v in ("old","new")}
CHANGES.update(pre_fix=BASE,fix=FIX)
FILE="onnxruntime/test/providers/cpu/tensor/tile_op_test.cc"
TESTS=HERE/"rollback_tests.csv"
MANIFEST="rollback_builds.csv"
VARIANTS=("fix","from_input","from_output")


def tests():
    assert git("rev-parse",FIX+"^1").decode().strip()==BASE
    for name,sha in CHANGES.items():
        blob=git("show",sha+":"+FILE)
        text=blob.decode()
        assert "RunTestWrapper<float>();" in text
        region=text[text.index("void RunTestWrapper()"):]
        region=region[:region.index("\n}")]
        region=re.sub("//[^\n]*","",region)
        examples=re.findall(r"RunTest<T>\((.*?)\);",region,re.DOTALL)
        assert len(examples)==region.count("RunTest<T>")
        for j,src in enumerate(examples):
            fields=[json.loads("["+g+"]") for g in re.findall(r"\{([^{}]*)\}",src)]
            if name=="fix":
                x,r=fields
            else:
                _,x,r,_,_,_=fields
            assert len(x)==len(r)
            yield dict(stage=name,revision=sha,ordinal=j,shape=json.dumps(x),repeat=json.dumps(r),
                       selection="empty" if not prod(r) else "identity" if prod(r)==1 else "measure",
                       test_hash=digest(blob))


def revision(name):
    version=CHANGES.get(name,FIX)
    reads={}
    def get(path):
        text=git("show",version+":"+path)
        reads[path]=digest(text)
        return text.decode()
    op="tile"
    code,info=compose(PR,op,name,get)
    guard="if (blocksPerGrid < 128)"
    if name in VARIANTS:
        assert code.count(guard)==2
    if name in ("from_output","from_input"):
        code=code.replace(guard,"if (true)" if name=="from_output" else "if (false)")
    return code,dict(arm=name,sha=version,raw=reads[changed(PR)],source=digest(code),launch_unit=info["unit"],
                     wrapper=info["binding"],inputs=json.dumps(reads,sort_keys=True),
                     arch=TARGET,flags=digest("\n".join(FLAGS)))


def build(name):
    code,record=revision(name)
    where=library(REPAIR,name).parent
    where.mkdir(parents=True,exist_ok=True)
    (where/"export.map").write_text(EXPORT)
    (where/"operator.cu").write_text(code)
    with (where/"compile.log").open("w") as log:
        subprocess.run(["nvcc",*FLAGS],cwd=where,stdout=log,stderr=subprocess.STDOUT,check=True)
    return dict(**record,compiled=digest((where/"operator.so").read_bytes()))


def main(record):
    if record:
        write_csv(TESTS,list(tests()))
        return
    assert read(TESTS)==[{k:str(v) for k,v in row.items()} for row in tests()]
    prior={x["side"]:x for x in read(RESULTS/PREVIOUS) if int(x["pr"])==PR}
    entries=[]
    for name in ("old","new","pre_fix"):
        _,out=revision(name)
        original=prior["old" if name=="old" else "new"]
        for k,v in (("source","source"),("raw","sha256"),("inputs","inputs"),
                    ("arch","arch"),("flags","command")):
            assert str(out[k])==original[v],(name,k)
        entries.append(dict(**out,compiled=original["compiled"]))
    with ThreadPoolExecutor(max_workers=3) as pool:
        entries.extend(pool.map(build,VARIANTS))
    write_csv(RESULTS/MANIFEST,entries)
    print("Tile launchers ready",len(entries))


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("--record",action="store_true")
    main(p.parse_args().record)
