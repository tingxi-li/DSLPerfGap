"""L. Parse developer workload tables, preserving order and duplicate entries."""
from argparse import ArgumentParser
import ast
import json
from pathlib import Path
import re
from typing import NamedTuple

from .aten_frame import PROJECT,digest
from .build import HERE
from .design import read
from .lanes_frame import revisions
from .stats import write_csv

META=HERE/"lanes_evidence.csv"
EXAMPLES=HERE/"lanes_examples.csv"
EVIDENCE={
    43354:("proxy","no dimensions, kernel only, not a training test"),
    97090:("body","histc table, floating inputs only, histogram forward and zeroing"),
    103314:("partial","all cumsum table shapes, assume FP32"),
    115013:("body","upper triangle timing table, includes in-place and duplicate entries"),
    125362:("partial","before/after table, assume no padding, unit stride and dilation, no bias"),
    151917:("proxy","correctness example in appendix, timing dimensions not in reland body"),
    152380:("script","default BF16 shape and both index widths, isolate index_select stage"),
}
DOCUMENTED=(97090,115013,152380)
PUBLIC=tuple(p for p,v in EVIDENCE.items() if v[0]!="proxy")


class Work(NamedTuple):
    shape:tuple
    params:tuple=()
    dtype:str="fp32"
    values:str="uniform"
    layout:str="aligned"

    def serialize(self):
        return dict(shape="x".join(map(str,self.shape)),params=" ".join(map(str,self.params)),
                    dtype=self.dtype,values=self.values,layout=self.layout)


def restore(row):
    return Work(tuple(map(int,row["shape"].split("x"))),tuple(map(int,row["params"].split())),
                row["dtype"],row["values"],row["layout"])


def points(text):
    assert "warp" in text[43354] and "repeat" in text[43354]
    yield 43354,Work((4096,),(1048576,),"i64","equal")
    part=text[97090].split("## torch.histc (float32)")[1].split("## torch.histc (int64)")[0]
    rows=re.findall(r"2\*\*(\d+) \| (\d+) \| (random.uniform|narrow[^|]+) \|",part)
    assert len(rows)==12 and "min=0., max=1." in text[97090]
    for power,bins,density in rows:
        yield 97090,Work((2**int(power),),(int(bins),),values="wide" if "random" in density else "narrow")
    pairs=re.findall(r"\|\s*\((\d+), (\d+)\)\s*\|",text[103314])
    assert len(pairs)==12 and "A100" in text[103314]
    for m,n in pairs:
        yield 103314,Work((int(m),int(n)),values="sign")
    triangles=re.findall(r"\| (triu_?) \| (\w+) \| (\[[\d, ]+\]) \| (-?\d+) \|",text[115013])
    assert len(triangles)==32
    for fn,t,shape,k in triangles:
        yield 115013,Work(tuple(ast.literal_eval(shape)),(1,int(k),int(fn.endswith("_"))),
                          t.replace("float","fp").replace("int","i"))
    expr=r"(?m)^\s*\d+\s+"+r"\s+".join([r"(\d+)\.0"]*6)+r"\s+"
    left,right=text[125362].split("After")
    conv=re.findall(expr,left)
    assert conv==re.findall(expr,right) and len(conv)==14
    for row in conv:
        b,c,h,w,kh,kw=map(int,row)
        for dtype in ("fp32","fp16"):
            yield 125362,Work((b,c,h,w),(kh,kw,1,0,1),dtype,values="ternary")
    assert "#151490" in text[151917] and "#151753" in text[151917] and "(16, 2, 16)" in text[151917]
    yield 151917,Work((65536,256),(8192,0),"fp16")
    body=text[152380]
    assert all(s in body for s in ('default="bf16"','D1 = 192','D2 = 156','torch.randn(24, D1, D2)',
       'torch.cuda.manual_seed(42)','low=100, high=1600, size=(24,)','torch.index_select(input_tensor, 0, idx32)'))
    for bits in (64,32):
        yield 152380,Work((24,192,156),(0,bits),"bf16","script")


def inspect(path):
    raw=json.loads(path.read_text())
    text={p:raw[str(p)]["body"] for p in EVIDENCE}
    history=revisions()
    rows=[]
    for pr,(grade,note) in EVIDENCE.items():
        q=raw[str(pr)]
        assert q["number"]==pr and q["url"]==history[pr]["url"]
        rows.append(dict(pr=pr,record=q["url"],api_merged=int(q["merged"]),
                         landing=PROJECT+"/commit/"+history[pr]["new"],body_hash=digest(text[pr]),
                         evidence=grade,note=note))
    cases=[]
    for p,item in points(text):
        j=sum(q["pr"]==p for q in cases)
        z=dict(pr=p,ordinal=j,evidence=EVIDENCE[p][0],public=int(p in PUBLIC),
               documented=int(p in DOCUMENTED),**item.serialize())
        assert restore(z)==item
        cases.append(z)
    assert set(history)==set(EVIDENCE)=={z["pr"] for z in cases}
    return rows,cases


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("json",type=Path,help="PR responses keyed by number, including URL, number, merged and body")
    p.add_argument("--record",action="store_true")
    a=p.parse_args()
    for path,rows in zip((META,EXAMPLES),inspect(a.json),strict=True):
        if a.record:
            write_csv(path,rows)
        assert read(path)==[{k:str(v) for k,v in t.items()} for t in rows]
        print(path.name,len(rows))
