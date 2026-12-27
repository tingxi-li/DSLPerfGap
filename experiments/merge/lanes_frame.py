"""L. Apply a second, non-overlapping file family to the fixed K history."""
from argparse import ArgumentParser
import json

from .aten_frame import FRAME,PROJECT,digest,git,init
from .build import HERE
from .design import read
from .lanes_extract import FILES,SELECT,original_path,source_files
from .stats import write_csv

TARGETS=set(FILES.values())|{"IndexKernel.cu","GridSampler.cu","DilatedMaxPool2d.cu"}
EXCLUDE={
    "other platform":{5,7,8,10,29,30,44,45,50},
    "revert":{6,9,14,15,81},
    "withdrawn then replaced by 151917":{16,17},
    "derivative only":{80,82,121,162,163},
    "numerical accuracy":{86,94},
    "tooling or API changes":{93,148},
    "shared infrastructure rather than targeted operator":{197},
}
SCOPE=HERE/"lanes_scope.csv"
INDEX=HERE/"lanes_revisions.csv"


def selection():
    included={}
    for r in read(FRAME):
        match=TARGETS.intersection(json.loads(r["changes"]))
        if not match:
            continue
        assert r["action"]=="scope"
        i=int(r["ordinal"])
        reason=[name for name,ids in EXCLUDE.items() if i in ids]
        if not reason:
            p=int(r["pr"])
            assert p not in included and FILES[SELECT[p]] in match
            included[p]=i
        else:
            assert len(reason)==1
        yield dict(ordinal=i,pr=r["pr"],author=r["author"],new=r["new"],url=r["url"],
                   files=" ".join(sorted(match)),include=int(not reason),reason=reason[0] if reason else "forward implementation")
    assert set(included)==set(SELECT)


def read_files(pr,sha,side):
    return {f:git("show",sha+":"+original_path(f)) for f in source_files(pr,side)}


def material():
    frame=read(FRAME)
    for r in sorted(selection(),key=lambda z:int(z["pr"])):
        if not r["include"]:
            continue
        z=frame[r["ordinal"]]
        pr=int(z["pr"])
        q={k:z[k] for k in ("pr","date","author","old","new","url")}
        file=FILES[SELECT[pr]]
        q.update(op=SELECT[pr],path=file)
        for side in ("old","new"):
            raw=read_files(pr,z[side],side)
            q[side+"_source"]=digest(raw[file])
            q[side+"_files"]=json.dumps({k:digest(v) for k,v in raw.items()},sort_keys=True)
            q[side+"_url"]=PROJECT+"/blob/"+z[side]+"/"+original_path(file)
        assert q["old_source"]!=q["new_source"]
        yield q


def revisions():
    rows={int(x["pr"]):x for x in read(INDEX)}
    assert {k:v["op"] for k,v in rows.items()}==SELECT
    return rows


def checked(write=False,fetch=False):
    init(fetch)
    scope=list(selection())
    for path,rows in ((SCOPE,scope),(INDEX,list(material()))):
        if write:
            write_csv(path,rows)
        assert read(path)==[{k:str(v) for k,v in r.items()} for r in rows]
    for pr,row in revisions().items():
        assert git("rev-parse",row["new"]+"^1").decode().strip()==row["old"]
    print("L",len(scope),len(SELECT),len({r["author"] for r in revisions().values()}))


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("--record",action="store_true")
    p.add_argument("--fetch",action="store_true")
    args=p.parse_args()
    checked(args.record,args.fetch)
