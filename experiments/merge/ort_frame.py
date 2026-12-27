"""Tensor operation changes in ONNX Runtime before release v1.17.0."""
import argparse
import csv
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import subprocess

from .build import HERE
from .stats import write_csv

TIP="5f0b62cde54f59bdeac7978c9f9c12d0a4bc56db"
FOLDER="onnxruntime/core/providers/cuda"
TENSOR=FOLDER+"/tensor"
PROJECT="https://github.com/microsoft/onnxruntime"
SOURCE=Path(os.environ.get("MERGE_DATA","/tmp/merge_study"))/"onnxruntime"
MATCH=r"optim|\bimprov|faster|perf|speed|accelerat|latency|vectoriz|throughput|tune|regress|\bfast "
OPS={
    2624:"expand",2626:"resize",2628:"scatter_elements",3799:"where",4012:"onehot",
    4233:"transpose",4753:"slice",4989:"gather_elements",6376:"tile",6561:"tile",
    7592:"upsample",8154:"gather_elements",8408:"pad",8928:"transpose",9648:"tile",
    10891:"transpose",11053:"tile",11374:"gather_elements",12175:"split",13641:"slice",
}
EXCLUSIONS={
    2139:"introduces EyeLike without preceding CUDA implementation",
    3303:"shared metadata transport across nine paths rather than a targeted operation",
    6504:"enablement on another platform",
    8833:"specialized entry not activated by the operator in the inference path at this revision",
    10307:"NonZero size depends on input data and requires a different timing contract",
    14992:"changed atomic addition path not invoked for forward GatherElements",
}
LEDGER=HERE/"ort_frame.csv"
INDEX=HERE/"ort_revisions.csv"


def git(*args):
    return subprocess.check_output(["git","-C",str(SOURCE),*args])


def changed(pr):
    name=OPS[pr]
    return TENSOR+"/"+name+("" if name=="onehot" else "_impl")+".cu"


def history():
    cmd=["log","--first-parent","--format=%H%x00%P%x00%cs%x00%an%x00%s",
         TIP,"--",TENSOR+"/*.cu"]
    authors={}
    for row in git(*cmd).decode().splitlines():
        oid,parents,day,who,title=row.split("\0")
        selected=bool(re.search(MATCH,title,re.I))
        label=re.search(r"\(#(\d+)\)",title)
        pr=int(label[1]) if label else 0
        out=dict(new=oid,old=parents.split()[0] if parents else "",date=day,
                 title=title,match=int(selected),pr=pr or "",author=authors.setdefault(who,len(authors)+1),
                 action="",op="",reason="",url=PROJECT+"/pull/"+str(pr) if pr else "")
        if selected:
            assert pr in OPS or pr in EXCLUSIONS,title
            out.update(action="measure" if pr in OPS else "exclude",op=OPS.get(pr,""),
                       reason=EXCLUSIONS.get(pr,""))
        yield out


def selected(records):
    assert len(records)==104
    candidates=[x for x in records if x["match"]]
    assert len(candidates)==26 and {x["pr"] for x in candidates}==set(OPS)|set(EXCLUSIONS)
    return sorted((x for x in candidates if x["pr"] in OPS),key=lambda v:v["pr"])


def record(args):
    entries=list(history())
    live=selected(entries)
    if args.meta:
        pr_info={}
        for path in args.meta:
            pr_info.update(json.loads(path.read_text()))
        for x in entries:
            if x["match"]:
                pr=pr_info[str(x["pr"])]
                assert pr["merged"] and pr["merge_commit_sha"]==x["new"] and pr["number"]==x["pr"]
    paths=[]
    for item in live:
        p=item["pr"]
        name=changed(p)
        rev=dict(pr=p,op=OPS[p],author=item["author"],url=item["url"],date=item["date"],
                 old=item["old"],new=item["new"],entry=name)
        for side in ("old","new"):
            content=git("show",item[side]+":"+name)
            rev[side+"_sha256"]=sha256(content).hexdigest()
            rev[side+"_url"]=PROJECT+"/blob/"+item[side]+"/"+name
        assert rev["old_sha256"]!=rev["new_sha256"]
        paths.append(rev)
    if args.record:
        write_csv(LEDGER,entries)
        write_csv(INDEX,paths)
    else:
        for path,rows in ((LEDGER,entries),(INDEX,paths)):
            with path.open() as f:
                assert list(csv.DictReader(f))==[{k:str(v) for k,v in x.items()} for x in rows]
    print(len(entries),"commits,",len(paths),"PRs,",len(set(OPS.values())),"ops,",
          len({x["author"] for x in live}),"distinct commit author labels")


def revisions():
    with INDEX.open() as source:
        out={int(x["pr"]):x for x in csv.DictReader(source)}
    assert {k:r["op"] for k,r in out.items()}==OPS
    return out


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--meta",nargs="+",type=Path)
    p.add_argument("--record",action="store_true")
    record(p.parse_args())
