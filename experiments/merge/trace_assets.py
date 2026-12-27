"""Public expert ID traces. Keep only IDs on disk and use data without pickles."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import subprocess

from experiments.pilot.assets import DATA,digest
from .build import HERE
from .design import read
from .stats import write_csv

BASE=DATA/"merge_routes"
REV="7dd8d9cca234d89d4a39fe714855a04beff48477"
REPO="whitebadlabs/moe-routing-traces"
FAMILIES=("gptoss","qwen3moe","qwen36","dsv2lite")
MANIFEST=HERE/"trace_sources.csv"


def fetch(entry):
    path=BASE/entry["file"]
    path.parent.mkdir(parents=True,exist_ok=True)
    if not path.is_file():
        tmp=path.with_name(path.name+".part")
        url=f"https://huggingface.co/datasets/{REPO}/resolve/{REV}/"+entry["file"]
        subprocess.run(["curl","-fsSL","--retry","4","--connect-timeout","15",url,"-o",tmp],check=True)
        assert tmp.stat().st_size==int(entry["size"])
        if entry["sha256"]:
            assert digest(tmp)==entry["sha256"]
        else:
            expected=b"blob "+str(entry["size"]).encode()+b"\0"
            assert hashlib.sha1(expected+tmp.read_bytes()).hexdigest()==entry["oid"]
        tmp.replace(path)
    actual=digest(path)
    assert not entry["sha256"] or actual==entry["sha256"]
    return dict(entry,sha256=actual)


def paths(key):
    return tuple(BASE/key/(key+"_v1."+suffix) for suffix in ("json","npz"))


def verify(key):
    rows=[r for r in read(MANIFEST) if r["file"].startswith(key+"/")]
    assert len(rows)==2
    for r in rows:
        path=BASE/r["file"]
        assert r["sha256"]==digest(path)
    return rows


def inventory(meta):
    j=json.loads(Path(meta).read_text())
    assert j["sha"]==REV and j["id"]==REPO
    for r in j["siblings"]:
        if r["rfilename"].split("/")[0] in FAMILIES:
            yield dict(repo=REPO,revision=REV,file=r["rfilename"],size=r["size"],
                       oid=r["blobId"],sha256=r.get("lfs",{}).get("sha256",""))


if __name__=="__main__":
    import sys
    base=list(inventory(sys.argv[1])) if sys.argv[1:] else read(MANIFEST)
    with ThreadPoolExecutor(max_workers=2) as pool:
        rows=list(pool.map(fetch,base))
    if sys.argv[1:]:
        write_csv(MANIFEST,rows)
    for name in FAMILIES:
        print(name,len(verify(name)))
