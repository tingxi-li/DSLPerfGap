"""Offline evidence of static control flow in the six disassembled Swin kernels."""
from argparse import ArgumentParser
from hashlib import sha256
from itertools import groupby
import re
import subprocess

from .build import RESULTS
from .design import read
from .framework_build import DIRECTORY
from .graph_report import ROOT
from .soft_round_code import verify,NAMES
from .stats import write_csv

RAW="fw_round_listing.csv"


def capture(root=RESULTS):
    raw=[]
    for z in verify(root):
        folder="" if z["arm"]=="original" else z["arm"]
        path=DIRECTORY/folder/f'{z["pr"]}-new'/"operator.so"
        assert sha256(path.read_bytes()).hexdigest()==z["library"]
        out=subprocess.run(["cuobjdump","--dump-sass","--function",z["kernel"],str(path)],
                           check=True,capture_output=True).stdout.decode()
        assert out.count("Function :")==1 and "Function : "+z["kernel"]+"\n" in out
        lines=[t.strip() for t in out.splitlines() if t.strip().startswith("/*") and ";" in t]
        authenticate(z,lines)
        raw.extend(dict(pr=z["pr"],arm=z["arm"],row=j,sass=s) for j,s in enumerate(lines))
    write_csv(root/RAW,raw)


def authenticate(z,lines):
    src="\n".join(lines)
    assert sha256(src.encode()).hexdigest()==z["listing"] and len(lines)==int(z["instructions"])
    for name,op in NAMES.items():
        assert src.count(op)==int(z[name])


def parse(s):
    m=re.match(r"/\*([0-9a-f]+)\*/\s+(.+?)\s*;",s)
    return int(m[1],16)," ".join(m[2].split())


def branches(code):
    """Recognize an FCHK predicate that guards a forward skip over CALL.

    Only count contiguous local patterns with no other predicate writer,
    intervening branch or jump before the matching BRA. Do not attempt to
    determine what happened dynamically.
    """
    for i,(ip,text) in enumerate(code):
        m=re.fullmatch(r"FCHK (P\d+), (R\d+)(?:\.reuse)?, (R\d+)(?:\.reuse)?",text)
        if not m:
            continue
        p,x,y=m.groups()
        d=dict(check=hex(ip),predicate=p,x=x,y=y,branch="",call="",resume="",dest="",matched=0)
        for j,(pc,t) in enumerate(code[i+1:i+15],start=i+1):
            q=re.fullmatch("@!"+p+r" BRA (0x[0-9a-f]+)",t)
            if q:
                addr=int(q[1],16)
                block=code[j+1:j+10]
                inside=[(pos,op) for pos,op in block if pos<addr]
                if not any(pos==addr for pos,_ in block):
                    break
                calls=[(pos,op.split()[-1]) for pos,op in inside if op.startswith("CALL.")]
                if len(calls)==1 and not any("BRA " in v for _,v in inside):
                    d.update(matched=1,branch=hex(pc),call=hex(calls[0][0]),dest=calls[0][1],resume=hex(addr))
                break
            if any(v in t.split() for v in ("BRA","RET","EXIT")) or "CALL." in t or re.search(r"\b"+p+r",",t):
                break
        yield d


def inspect(root=RESULTS):
    signed={(z["pr"],z["arm"]):z for z in verify(root)}
    rows=read(root/RAW)
    for k,g in groupby(rows,lambda r:(r["pr"],r["arm"])):
        z=signed.pop(k)
        cells=list(g)
        assert [int(x["row"]) for x in cells]==list(range(len(cells)))
        lines=[x["sass"] for x in cells]
        authenticate(z,lines)
        seq=list(map(parse,lines))
        assert [ip for ip,_ in seq]==list(range(0,16*len(seq),16))
        detail=list(branches(seq))
        assert len(detail)==sum(s.startswith("FCHK ") for a,s in seq)
        yield dict(**z,checks=len(detail),skip=sum(s["matched"] for s in detail),
                   destinations=len({s["dest"] for s in detail if s["matched"]})),detail
    assert not signed


def main(root=RESULTS,dest=ROOT):
    info=list(inspect(root))
    spans=[dict(pr=t["pr"],arm=t["arm"],**v) for t,y in info for v in y]
    write_csv(dest/"soft_round_branches.csv",spans)
    write_csv(dest/"soft_round_static.csv",[t for t,y in info])
    for t,_ in info:
        print(t["pr"],t["arm"],t["checks"],t["skip"],t["destinations"])


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("--capture",action="store_true")
    if p.parse_args().capture:
        capture()
    else:
        main()
