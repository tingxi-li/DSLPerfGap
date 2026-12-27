"""Local, verifiable snapshots of two public sparse language models."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import subprocess

from experiments.pilot.assets import digest
from .build import HERE
from .design import read
from .models import directory
from .stats import write_csv

MANIFEST=HERE/"moe_weights.csv"
KEYS={"olmoe":"allenai/OLMoE-1B-7B-0924","qwenmoe":"Qwen/Qwen1.5-MoE-A2.7B"}


def get(row):
    path=directory(row["id"])/row["file"]
    path.parent.mkdir(exist_ok=True,parents=True)
    if not path.exists():
        url="https://huggingface.co/{repo}/resolve/{revision}/{file}".format(**row)
        tmp=path.with_name(path.name+".part")
        subprocess.run(["curl","-fsSL","--retry","5","--retry-all-errors","--connect-timeout","15",
                        url,"-o",tmp],check=True)
        assert tmp.stat().st_size==int(row["size"]), (path,tmp.stat().st_size,row["size"])
        if row.get("sha256"):
            assert digest(tmp)==row["sha256"]
        else:
            tag=b"blob "+str(row["size"]).encode()+b"\0"
            assert hashlib.sha1(tag+tmp.read_bytes()).hexdigest()==row["oid"]
        tmp.replace(path)
    assert path.stat().st_size==int(row["size"])
    got=digest(path)
    assert not row.get("sha256") or row["sha256"]==got, path
    print("checked",path.name,flush=True)
    return dict(row,sha256=got)


def verify(key):
    rows=[r for r in read(MANIFEST) if r["id"]==key]
    for row in rows:
        file=directory(key)/row["file"]
        assert file.stat().st_size==int(row["size"]) and digest(file)==row["sha256"]
    assert len(rows)>5
    return rows


def shape(data):
    for key,repo in KEYS.items():
        obj=json.loads((data/(repo.split("/")[-1]+".json")).read_text())
        assert not obj["gated"] and not obj["private"]
        for f in obj["siblings"]:
            path=f["rfilename"]
            if not path.endswith((".json",".safetensors")) and path not in ("merges.txt","LICENSE","README.md"):
                continue
            yield dict(id=key,repo=repo,revision=obj["sha"],file=path,size=f["size"],oid=f["blobId"],
                       sha256=f.get("lfs",{}).get("sha256",""))


if __name__=="__main__":
    import sys
    inputs=list(shape(Path(sys.argv[1]))) if sys.argv[1:] else read(MANIFEST)
    with ThreadPoolExecutor(max_workers=3) as pool:
        ready=list(pool.map(get,inputs))
    if sys.argv[1:]:
        write_csv(MANIFEST,ready)
