"""Reconstruct the separate row-operator frame in llama.cpp."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess

from .build import HERE
from .stats import write_csv

TIP = "237d04487aef89b40e1b564bda5843308ac71b48"
SOURCE = Path(os.environ.get("MERGE_DATA", "/tmp/merge_study"))/"llama.cpp"
FOLDER = "ggml/src/ggml-cuda"
FILES = ("argmax","argsort","count-equal","cumsum","getrows","mean",
         "moe-weighted-reduction","norm","softmax","sum","sumrows","top-k")
REGEX = r"optim|perf|speed|improv|faster|accelerat|latency|throughput|vectoriz|tune|regress|replace|fast "
BASE = "https://github.com/ggml-org/llama.cpp/pull/"
# One CUDA operator per non-excluded match. IDs are the upstream PR numbers.
CASES = {
    10441: ("argmax", "ggml_cuda_argmax", "f32", "ARGMAX test table"),
    15132: ("sumrows", "ggml_cuda_op_sum_rows", "f32", "Gemma3n size range and row reduction study"),
    15715: ("norm", "ggml_cuda_op_rms_norm", "f32", "RMS with and without scale, model-level comparison"),
    18343: ("cumsum", "ggml_cuda_op_cumsum", "f32", "Fallback change, separate contiguous control"),
    18362: ("cumsum", "ggml_cuda_op_cumsum", "f32", "CUB dispatch, same file as 18343"),
    18930: ("argsort", "ggml_cuda_op_argsort", "f32", "ARGSORT table, ascending"),
    25929: ("getrows", "ggml_cuda_op_get_rows", "f32", "Shared backend, ROCm motivation"),
    28713: ("top-k", "ggml_cuda_op_top_k", "f32", "CUDA path available with toolkit CUB"),
    33137: ("norm", "ggml_cuda_op_rms_norm", "bf16", "BF16 only, same file as 15715"),
}
EXCLUDE = {8006: "Reorganize tree and improve CMake",
           15433: "FP16 guard simplification, no target FP32 row operation change",
           22522: "PDL for Hopper and newer"}


def git(*args):
    return subprocess.check_output(["git","-C",SOURCE,*args],text=True)


def history():
    lines=git("log","--first-parent","--format=%H%x09%cI%x09%s",TIP,"--",
              *(f"{FOLDER}/{f}.cu" for f in FILES)).splitlines()
    for line in lines:
        sha,stamp,title=line.split("\t",2)
        number=re.search(r"\(#(\d+)\)",title)
        candidate=bool(re.search(REGEX,title,re.I))
        yield dict(tip=TIP,sha=sha,time=stamp,title=title,pr=int(number[1]) if number else None,
                   candidate=int(candidate))


def included(records, metadata):
    found=set()
    for r in records:
        if not r["candidate"]:
            continue
        pr=r["pr"]
        assert pr not in found
        found.add(pr)
        ext=metadata[str(pr)]
        assert ext["merged"] and ext["merge_commit_sha"]==r["sha"]
        assert ext["url"]==BASE+str(pr)
        old=git("rev-parse",r["sha"]+"^1").strip()
        op,api,dtype,note=CASES[pr] if pr in CASES else ("","","",EXCLUDE[pr])
        if op:
            for sha in (old,r["sha"]):
                assert api+"(" in git("show",f"{sha}:{FOLDER}/{op}.cu")
        yield dict(pr=pr,url=ext["url"],merged_at=ext["merged_at"],old=old,new=r["sha"],
                   include=int(pr in CASES),op=op,api=api,dtype=dtype,note=note,
                   body_sha256=hashlib.sha256((ext["body"] or "").replace("\r","").encode()).hexdigest())
    assert found == set(CASES) | EXCLUDE.keys()


def revisions():
    with (HERE/"ggml_revisions.csv").open() as f:
        return {int(r["pr"]):r for r in csv.DictReader(f) if r["include"]=="1"}


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--metadata",type=Path,help="Rebuild PR annotations with pinned responses")
    a=p.parse_args()
    hits=list(history())
    if a.metadata:
        corpus=list(included(hits,json.loads(a.metadata.read_text())))
        write_csv(HERE/"ggml_revisions.csv",corpus)
        write_csv(HERE/"ggml_frame.csv",hits)
    else:
        with (HERE/"ggml_frame.csv").open() as f:
            stored=list(csv.DictReader(f))
        assert stored==[{k:str(v) if v is not None else "" for k,v in r.items()} for r in hits]
    print(len(hits),sum(x["candidate"] for x in hits),len(revisions()))
