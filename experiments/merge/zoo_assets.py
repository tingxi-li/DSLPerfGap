"""J3. Rebuild the operator census of the ONNX validated manifest and fetch inputs.

In a measurement copy only. Full census requires ~25 GB. Default fetches only
the models reaching selection (and the T5 encoder), checking immutable hashes.
No models are loaded through pickle or remote Python code.
"""
from argparse import ArgumentParser
from collections import Counter
from importlib import metadata
import hashlib
import json
import os
from pathlib import Path
import re
import sys
from urllib.parse import quote

from .build import HERE
from .design import read
from .stats import write_csv

ROOT=Path(os.environ.get("MERGE_DATA","/tmp/merge_study")).resolve()
ZOO=ROOT/"zoo"
PINS=HERE/"zoo-requirements.txt"
INDEX=HERE/"zoo_index.csv"
CENSUS=HERE/"zoo_census.csv"
ZCOMMIT="c5cae0f1942c8d7727372c7b1f6b485aa39e4421"
GIT="https://media.githubusercontent.com/media/onnx/models/"+ZCOMMIT+"/"
HEADER="f217402897f40ebba457e2421bc0a4702771968e"
EXTRA={
    "zoo-manifest.json":("https://raw.githubusercontent.com/onnx/models/"+ZCOMMIT+"/ONNX_HUB_MANIFEST.json",
                         "569ccd009a5cdc885bac88a1ceaf72e69e69262f0e1c9d16ef5a7339021a2904"),
    "onnxruntime_c_api.h":("https://raw.githubusercontent.com/microsoft/onnxruntime/"+HEADER+
                           "/include/onnxruntime/core/session/onnxruntime_c_api.h",
                           "d683537d0fdc29e977b5520f7f15d87a0ac212ae6d94fa9be8893a52655621ae"),
    "bert.json":("https://huggingface.co/google-bert/bert-base-uncased/resolve/"
                 "86b5e0934494bd15c9632b12f734a8a67f723594/tokenizer.json",
                 "ce64fce797c24f68df90b40a3f74f579b336a493db14bd583fd520ea0d8c9a98"),
    "t5.json":("https://huggingface.co/google-t5/t5-base/resolve/"
               "a9723ea7f1b39c1eae772870f3b547bf6ef7e6c1/tokenizer.json",
               "d2acde0d8d71dd30a711834b07781b9c89feaac33fd332f60507699282740066"),
    "dev-v1.1.json":("https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v1.1.json",
                     "95aa6a52d5d6a735563366753ca50492a658031da74f301ac5238b03966972c9"),
}
OPS=("Tile","OneHot","GatherElements")
PANEL=(0,1,2,3,10,157,158,159,160,167,169,170,171)
MODELS=(3,10,159,167,171)
SELECTION=(*PANEL,11)


def runtime():
    overlay=ROOT/"ortrt"
    pins=dict(line.split("==") for line in PINS.read_text().splitlines())
    installed={d.name:d.version for d in metadata.distributions(path=[str(overlay)])}
    for pkg,pin in pins.items():
        assert installed[pkg]==pin,(pkg,pin)
    if str(overlay) not in sys.path:
        sys.path.insert(0,str(overlay))
    return pins


def digest(p):
    with Path(p).open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def retrieve(p,expected,urls):
    if p.exists():
        assert digest(p)==expected,p
        return
    import requests
    from requests.adapters import HTTPAdapter
    from urllib3.util import Retry
    tmp=p.with_name(p.name+".partial")
    retry=Retry(total=4,backoff_factor=.7,status_forcelist=(429,500,502,503,504))
    with requests.Session() as session:
        session.mount("https://",HTTPAdapter(max_retries=retry))
        for u in urls:
            try:
                with session.get(u,stream=True,timeout=90) as r:
                    r.raise_for_status()
                    h=hashlib.sha256()
                    with tmp.open("wb") as out:
                        for chunk in r.iter_content(2**20):
                            h.update(chunk)
                            out.write(chunk)
                    if h.hexdigest()!=expected:
                        raise ValueError("digest mismatch")
                    tmp.replace(p)
                    return
            except (requests.RequestException,ValueError) as e:
                print(p.name,u[:38],type(e).__name__)
                tmp.unlink(missing_ok=True)
    raise RuntimeError("Cannot fetch "+str(p))


def index():
    return read(INDEX)


def check_index():
    frame=index()
    assert len(frame)==184 and len(set(x["digest"] for x in frame))==181
    for n,x in enumerate(frame):
        first=frame[int(x["file"])]
        assert first["digest"]==x["digest"] and first["file"]==first["id"]
        assert int(first["file"])<=n and int(x["id"])==n
        assert x["path"].startswith("validated/") and x["path"].endswith(".onnx")
        assert re.fullmatch(r"[0-9a-f]{64}",x["digest"]) and int(x["size"])>0
        assert x["url"] in (GIT+quote(x["path"]),) or re.fullmatch(
            r"https://huggingface.co/onnxmodelzoo/[^/]+/resolve/[0-9a-f]{40}/.+\.onnx",x["url"])
    assert all(frame[i]["file"]==str(i) for i in SELECTION)
    return frame


def model(i):
    r=index()[i]
    p=ZOO/(r["file"]+".onnx")
    assert p.stat().st_size==int(r["size"])
    return p


def build_index():
    # Called once, with pinned HF metadata cached by the discovery scan.
    seen={}
    src=json.loads((ZOO/"zoo-manifest.json").read_bytes())
    for i,r in enumerate(src):
        path=r["model_path"]
        m=r["metadata"]
        h=m["model_sha"]
        url=GIT+quote(path)
        if i!=3:
            data=json.load((ZOO/f"{i}.json").open())
            obj=next(x for x in data["siblings"] if x.get("lfs",{}).get("sha256")==h
                     or x["rfilename"]==Path(path).name)
            assert int(obj["size"])==int(m["model_bytes"])
            url="https://huggingface.co/"+data["id"]+"/resolve/"+data["sha"]+"/"+quote(obj["rfilename"])
        yield dict(id=i,file=seen.setdefault(h,i),name=r["model"],path=path,opset=r["opset_version"],
                   size=m["model_bytes"],digest=h,url=url)


def fetch(all_models,record=False):
    ZOO.mkdir(exist_ok=True,parents=True)
    for name,(url,h) in EXTRA.items():
        retrieve(ZOO/name,h,[url])
    if record:
        write_csv(INDEX,list(build_index()))
    src=json.loads((ZOO/"zoo-manifest.json").read_bytes())
    for r,info in zip(check_index(),src,strict=True):
        assert r["digest"]==info["metadata"]["model_sha"] and r["path"]==info["model_path"]
        assert r["size"]==str(info["metadata"]["model_bytes"]) and r["name"]==info["model"]
        assert r["opset"]==str(info["opset_version"])
        if r["file"]==r["id"] and (all_models or int(r["id"]) in SELECTION):
            p=ZOO/(r["file"]+".onnx")
            retrieve(p,r["digest"],[r["url"],GIT+quote(r["path"])])
            assert p.stat().st_size==int(r["size"])


def nested(g):
    for n in g.node:
        yield n
        for a in n.attribute:
            if a.HasField("g"):
                yield from nested(a.g)
            for sub in a.graphs:
                yield from nested(sub)


def scan(i):
    import onnx
    graph=onnx.load(model(i),load_external_data=False)
    g=graph.graph
    counts=lambda nodes:Counter(x.op_type for x in nodes if x.domain in ("","ai.onnx"))
    primary=counts(g.node)
    sub=counts(nested(g))-primary
    functions=sum((counts(nested(fn)) for fn in graph.functions),Counter())
    record=dict(nodes=len(g.node),functions=len(graph.functions))
    record.update({p:primary[p] for p in OPS})
    record.update({"nested_"+p:sub[p] for p in OPS})
    record.update({"func_"+p:functions[p] for p in OPS})
    return record


def census():
    tables={}
    for x in index():
        file=int(x["file"])
        if file not in tables:
            tables[file]=scan(file)
        yield dict(id=x["id"],file=x["file"],**tables[file])


def verify():
    table=read(CENSUS)
    hit=[]
    for r,entry in zip(table,check_index(),strict=True):
        assert r["id"]==entry["id"] and r["file"]==entry["file"]
        assert all(r[k]==table[int(entry["file"])][k] for k in r if k!="id")
        assert all(int(v)>=0 for v in r.values())
        assert all(not int(r[tag+p]) for tag in ("nested_","func_") for p in OPS)
        if any(int(r[k]) for k in OPS):
            hit.append(int(r["id"]))
    assert tuple(hit)==PANEL,hit
    return table


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("--full",action="store_true",help="Reconstruct the complete static screen")
    p.add_argument("--record",action="store_true",help="Initial creation from discovery metadata")
    a=p.parse_args()
    runtime()
    fetch(a.full,a.record)
    if a.full:
        table=[{k:str(v) for k,v in x.items()} for x in census()]
        if a.record:
            write_csv(CENSUS,table)
        assert table==verify()
    else:
        assert all(all(verify()[i][k]==str(v) for k,v in scan(i).items()) for i in SELECTION)
    print("Verified",184 if a.full else len(SELECTION),"manifest entries")
