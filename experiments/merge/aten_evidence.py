"""Extract benchmark dimensions from the public change records for K.

Raw discussion text is deliberately outside the project. Fetch the eight PRs,
issue 144645, comment 618373782 and the tutorial at the pinned revision to
repeat this optional evidence audit. All inference code uses only the ledgers.
"""
from argparse import ArgumentParser
import ast
from hashlib import sha1
import json
from pathlib import Path
import re

from .aten_frame import PROJECT,SELECT,digest,git,revisions
from .build import HERE
from .design import read
from .stats import write_csv

META=HERE/"aten_evidence.csv"
EXAMPLES=HERE/"aten_examples.csv"
PIN="989adb9a29496c22a36ef82ca69cad5dad536b9c"
TUTORIAL="https://github.com/triton-lang/triton/blob/"+PIN+"/python/tutorials/02-fused-softmax.py"
COMMENT=PROJECT+"/pull/36485#issuecomment-618373782"
ISSUE=PROJECT+"/issues/144645"
EVIDENCE={
    38557:("predecessor","predecessor mixed timing, forward replay only",COMMENT),
    46170:("body","direct forward script and timings",""),
    67977:("partial","example size without timing precision",""),
    70271:("proxy","internal benchmark names batch 10 only",""),
    83971:("proxy","transfer size of 67977 to bfloat16",PROJECT+"/issues/83970"),
    107287:("body","separate forward benchmark, 51 entries, one duplicate",""),
    122970:("linked","A100 table and linked tutorial",TUTORIAL),
    144679:("linked","example from associated issue before the change",ISSUE),
}
DOCUMENTED=(46170,107287,122970,144679)


def inspect(path):
    raw=json.loads(path.read_text())
    text={int(k):v["body"] for k,v in raw["bodies"].items()}
    rows=[]
    history=revisions()
    for pr,(grade,detail,extra) in EVIDENCE.items():
        q=raw["bodies"][str(pr)]
        assert q["number"]==pr and q["url"]==history[pr]["url"] and not q["merged"]
        rows.append(dict(pr=pr,record=q["url"],api_merged=int(q["merged"]),
                         landing=PROJECT+"/commit/"+history[pr]["new"],body_hash=digest(text[pr]),
                         evidence=grade,note=detail,supplement=extra))
    tutorial=raw["tutorial"]
    # The upstream repository uses 40-character git object identifiers.
    blob=tutorial.encode()
    assert sha1(f"blob {len(blob)}\0".encode()+blob).hexdigest()=="f2d4c11385867c27ab3a5b3af676384a170549f2"
    assert git("show",history[122970]["new"]+":.ci/docker/ci_commit_pins/triton.txt").decode().strip()==PIN
    assert "x_vals=[128 * i for i in range(2, 100)]" in tutorial and "args={'M': 4096}" in tutorial
    assert "x = torch.randn(M, N, device='cuda', dtype=torch.float32)" in tutorial
    assert "A100" in text[122970] and "Triton" in text[122970]
    assert "range(1020, 1030)" in raw["issue"] and "4096, cnt" in raw["issue"] and "torch.float32" in raw["issue"]
    assert "#144645" in text[144679]
    sizes=ast.literal_eval(re.search(r"l_inputs = (\[.*?\])",text[107287],re.S)[1])
    assert len(sizes)==51 and len(set(sizes))==50 and "torch.float, torch.half" in text[107287]
    assert "GroupNorm(8, 512)" in text[46170] and "torch.float" in text[46170]
    gg=ast.literal_eval(re.search(r"sizes = (\[.*?\])",text[46170])[1])
    assert gg==[(1024,512,14,14),(1024,512,7,7),(1024,512)]
    assert "32*196, 1024" in text[67977] and "batch-size=10" in text[70271]
    prior=re.findall(r"\(\((\d+), (\d+)\), \(0, 0\)\)",raw["comment"].split("===== PERF =====")[1])
    assert len(prior)==10 and "fp16" in raw["comment"] and "#36485" in text[38557]
    for x in rows:
        key={144679:"issue",38557:"comment",122970:"tutorial"}.get(x["pr"])
        x["support_hash"]=digest(raw[key]) if key else ""

    points=[]
    def put(pr,j,m,n,dtype="fp32",spatial=1):
        points.append(dict(pr=pr,ordinal=j,rows=m,width=n,spatial=spatial,dtype=dtype,
                           evidence=EVIDENCE[pr][0],public=int(pr in DOCUMENTED)))
    for j,(m,n) in enumerate(prior):
        put(38557,j,int(m),int(n),"fp16")
    for j,(m,n,*dims) in enumerate(gg):
        put(46170,j,m,n,spatial=dims[0]*dims[1] if dims else 1)
    for j,d in enumerate(("fp32","fp16")):
        put(67977,j,32*196,1024,d)
    put(70271,0,640,768)
    put(83971,0,32*196,1024,"bf16")
    for d in ("fp32","fp16"):
        for j,(m,n) in enumerate(sizes):
            put(107287,j,m,n,d)
    for i in range(2,100):
        put(122970,i-2,4096,128*i)
    for i in range(1020,1030):
        put(144679,i-1020,4096,i)
    return rows,points


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("path",type=Path)
    p.add_argument("--record",action="store_true")
    args=p.parse_args()
    items,points=inspect(args.path)
    for f,table in ((META,items),(EXAMPLES,points)):
        if args.record:
            write_csv(f,table)
        assert read(f)==[{k:str(v) for k,v in x.items()} for x in table]
        print(f.name,len(table))
