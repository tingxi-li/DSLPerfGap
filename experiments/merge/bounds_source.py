"""Source pins for the paired PyTorch launch limit change and its historical reversion."""
from argparse import ArgumentParser
import json
from pathlib import Path

from .aten_frame import TIP,git,objects,entries,digest
from .build import HERE
from .design import read
from .stats import write_csv

IDS = {
    60314: ("45ae2e786300682365a49cff27d737ac330c11e5", "0585daae83f4d68ad01bfbb30562a15f4aba22cb"),
    63431: ("383a33a0eb28ae454c0c8965650aea8ce1608943", "e2ddaec5cf6608b8e06667d4873505609ff1d674"),
}
CODE = {
    "aten/src/ATen/native/cuda": "TensorTopK.cu Sort.cu SortUtils.cuh SortingCommon.cuh SortingRadixSelect.cuh",
    "aten/src/THC": "THCScanUtils.cuh THCAsmUtils.cuh THCDeviceUtils.cuh THCNumerics.cuh THCTensorMathReduce.cuh THCAtomics.cuh",
    "aten/src/ATen/cuda/detail": "TensorInfo.cuh",
    "aten/src/ATen/cuda": "DeviceUtils.cuh",
    "aten/src/ATen": "CPUApplyUtils.h",
}
REFERENCES = HERE / "bounds_sources.csv"
SOURCES = {v:folder+"/"+v for folder,names in CODE.items() for v in names.split()}
HISTORY = ("prior", "landed", "before_revert", "reverted")
REVISIONS = dict(zip(HISTORY,(*IDS[60314],*IDS[63431]),strict=True))


def collect(fetch=False):
    ids=sorted(REVISIONS.values())
    commits=dict(objects(ids,"commit",False))
    for pr,(before,after) in IDS.items():
        assert git("rev-parse",after+"^").strip().decode()==before
        assert ("https://github.com/pytorch/pytorch/pull/"+str(pr)).encode() in commits[after]
    paths={(name,filename):tuple(p.split("/")) for name in HISTORY for filename,p in SOURCES.items()}
    current={k:commits[REVISIONS[k[0]]].split(b"\n")[0][5:].decode() for k in paths}
    for i in range(max(map(len,paths.values()))):
        dirs=sorted({current[key] for key in paths if len(paths[key])>i})
        links={k:dict(entries(v)) for k,v in objects(dirs,"tree",fetch)}
        for key,path in paths.items():
            if i<len(path):
                current[key]=links[current[key]][path[i]]
    blobs=dict(objects(sorted(set(current.values())),"blob",fetch))
    for a,b in zip(HISTORY[::2],HISTORY[1::2]):
        changed={fn for fn in SOURCES if current[a,fn]!=current[b,fn]}
        assert changed=={"TensorTopK.cu"},changed
    for (name,f),blob in current.items():
        yield dict(arm=name,pr=60314 if name in HISTORY[:2] else 63431,revision=REVISIONS[name],path=SOURCES[f],
                   blob=blob,sha256=digest(blobs[blob]),bytes=len(blobs[blob]))


def source(arm):
    rows=[t for t in read(REFERENCES) if t["arm"]==arm]
    assert {t["path"] for t in rows}==set(SOURCES.values())
    contents=dict(objects([t["blob"] for t in rows],"blob",False))
    out={}
    for t in rows:
        assert t["revision"]==REVISIONS[arm]
        raw=contents[t["blob"]]
        assert len(raw)==int(t["bytes"]) and digest(raw)==t["sha256"]
        out[Path(t["path"]).name]=raw.decode()
    return out


def check(fetch=False,write=False):
    values=list(collect(fetch))
    if write:
        assert not REFERENCES.exists()
        write_csv(REFERENCES,values)
    assert read(REFERENCES)==[{k:str(v) for k,v in row.items()} for row in values]
    for big,small in (("prior","landed"),("reverted","before_revert")):
        x,y=(source(k)["TensorTopK.cu"] for k in (big,small))
        assert x.count("1024")==2 and x.replace("1024","512")==y
    print(len(values),"source records with two exact inverse launch edits")


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("--fetch",action="store_true")
    p.add_argument("--write",action="store_true")
    args=p.parse_args()
    check(args.fetch,args.write)
