"""Static instruction counts for the six measured Swin kernels on A100."""
from hashlib import sha256
import subprocess

from .build import RESULTS
from .design import read
from .framework_build import DIRECTORY,digest
from .soft_round_design import PRS,SPECIAL,TYPES
from .stats import write_csv

NAME="fw_round_code.csv"
NAMES={"ex2":"MUFU.EX2 ","rcp":"MUFU.RCP ","calls":"CALL.","branches":"BRA ","shfl":"SHFL."}


def expected(root):
    for p in PRS:
        for kind in ("original",*TYPES):
            source="framework_builds.csv" if kind=="original" else f"fw_{kind}_builds.csv"
            q,=[t for t in read(root/source) if t["pr"]==str(p) and t["side"]=="new"]
            sym=SPECIAL[p]+("PKf" if kind!="original" else "")
            yield dict(pr=p,arm=kind,library=q["library"],kernel=sym)


def compile_stats():
    version=subprocess.check_output(["cuobjdump","--version"]).decode().splitlines()[-2]
    for z in expected(RESULTS):
        folder="" if z["arm"]=="original" else z["arm"]
        path=DIRECTORY/folder/f'{z["pr"]}-new'/"operator.so"
        assert digest(path.read_bytes())==z["library"]
        task=subprocess.run(["cuobjdump","--dump-sass","--function",z["kernel"],str(path)],capture_output=True)
        assert task.returncode==0
        blob=task.stdout.decode()
        assert blob.count("Function :")==1 and "Function : "+z["kernel"]+"\n" in blob
        code="\n".join(t.strip() for t in blob.splitlines() if t.strip().startswith("/*") and ";" in t)
        assert code and "MUFU.EX2" in code
        yield dict(z,disassembler=version,listing=sha256(code.encode()).hexdigest(),instructions=len(code.splitlines()),
                   **{name:code.count(item) for name,item in NAMES.items()})


def verify(root):
    rows=read(root/NAME)
    assert len(rows)==6
    for src,t in zip(expected(root),rows,strict=True):
        assert all(str(v)==t[k] for k,v in src.items())
        assert len(t["listing"])==64 and int(t["instructions"])>0
        assert all(int(t[k])>=0 for k in NAMES)
    return rows


if __name__=="__main__":
    write_csv(RESULTS/NAME,list(compile_stats()))
    print("static instruction counts",len(verify(RESULTS)))
