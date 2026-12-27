"""Rebuild the two-project title screen from the pinned first-parent histories."""
from argparse import ArgumentParser
from collections import Counter
import csv
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import subprocess

from .build import HERE
from .stats import write_csv


DATA = Path(os.environ.get("MERGE_DATA", "/tmp/merge_study"))
HISTORY = HERE / "framework_frame.csv"
PUBLIC = HERE / "framework_records.csv"
REPOS = {
    "of": ("Oneflow-Inc/oneflow", "flowgpu", "25c8978c1c8b1371ef6aa4187dae4495bd233c35"),
    "pd": ("PaddlePaddle/Paddle", "paddlegpu", "0a637b004dfe95408e4763180c0f7c489d779d97"),
}
PERF = re.compile(r"optimi|improv|faster|perf|speed|accelerat|latency|vectoriz|throughput|tune|regress|\bfast\b|优化|性能|提速|加速", re.I)
FAMILY = re.compile(r"soft[ _-]?max|layer[ _-]?norm|rms[ _-]?norm|group[ _-]?norm|prelu|arg[ _-]?m(?:ax|in)|top[ _-]?k|gather|segment[ _-]?sum|index[ _-]?select", re.I)
ATTEMPT = {
    # OneFlow
    3853:"softmax", 3987:"prelu", 4058:"softmax", 4977:"softmax", 6842:"layer",
    6869:"prelu", 7351:"gather", 7381:"segment", 9195:"layer", 9373:"group",
    9518:"layer", 10009:"topk",
    # Paddle
    21087:"topk", 28458:"gather", 29404:"softmax", 30217:"softmax", 30403:"topk",
    31630:"logsoftmax", 31821:"softmax", 32396:"logsoftmax", 38602:"softmax",
    38992:"logsoftmax", 39167:"layer", 39596:"group", 40612:"logsoftmax", 40941:"topk",
    43118:"layer", 43226:"fused_layer", 45312:"topk", 46535:"softmax",
    50362:"layer", 51131:"prelu", 65711:"fused_layer", 72225:"gather", 72623:"gather_nd",
    76890:"layer", 77098:"rms", 77337:"layer", 78321:"layer", 78409:"topk",
}
SPECIAL = {
    76890: "first implementation, reverted in #77032 and revised in #77337",
    77337: "narrower reintroduction of the #76890 path",
    78321: "mixed accuracy and performance, use default accuracy flag",
    9518: "LayerNorm as named, not its GroupNorm caller",
    65711: "first named change, fused layer normalization",
    4977: "standalone softmax only",
}
REJECT = {
    9380: "new RMSNorm implementation, no parent CUDA operator",
    8204: "embedding gradient caller only",
    15313:"memory objective for GroupNorm",
    30139:"parent copies tensors to host vectors and computes indices there",
    32863:"host IndexSelect implementation",
    46547:"P40 compatibility only",
    55639:"out-of-bounds repair",
    56877:"new mixed mask type, absent from the parent",
    77032:"withdrawal of #76890",
    77709:"backward path only",
}
assert len(ATTEMPT) == len(set(ATTEMPT)) == 40 and not ATTEMPT.keys() & REJECT.keys()
PR = frozenset(ATTEMPT) | frozenset(REJECT)


def git(project, *args):
    return subprocess.check_output(["git", "-C", DATA/REPOS[project][1], *args])


def screened(pr, day, title, files):
    if pr in ATTEMPT:
        return "attempt", SPECIAL.get(pr,"")
    if pr in REJECT:
        return "exclude", REJECT[pr]
    if day < "2019-01-01":
        return "exclude", "before 2019"
    if not pr:
        return "exclude", "no numbered PR in title"
    if not files:
        return "exclude", "no CUDA source or header candidate"
    for reason, expression in (
        ("backward only", "backward|grad|bwd"),
        ("loss or cross entropy", "cross.entrop"),
        ("different accelerator or CPU", "oneDNN|cpu|xpu|npu|cinn"),
        ("separate plugin", "trt|skiplayernorm|embedding layernorm|eltwise.layernorm"),
        ("build optimization", "compil"),
        ("collective or convolution", "all.gather|sparse conv"),
        ("graph rewrite, layout, API or validation", "gather if beam|error message|layout|API improvement"),
    ):
        if re.search(expression,title,re.I):
            return "exclude",reason
    raise ValueError((pr,day,title,files))


def candidates():
    authors = {}
    for project,(repo,_,tip) in REPOS.items():
        history = git(project,"log","--first-parent","--format=%H%x00%P%x00%cs%x00%an%x00%s",tip)
        for raw in history.decode().splitlines():
            sha,parents,date,author,title = raw.split("\0")
            if not PERF.search(title) or not FAMILY.search(title):
                continue
            old = parents.split()[0]
            numbers = re.findall(r"\(#(\d+)\)", title)
            pr = int(numbers[-1]) if numbers else 0
            delta = git(project,"diff-tree","--no-commit-id","--name-only","--no-renames","-r",old,sha)
            files = [x for x in delta.decode().splitlines() if x.endswith((".cu",".cuh",".h",".hpp"))]
            action,why = screened(pr,date,title,files)
            yield dict(project=project,repository=repo,pr=pr or "",date=date,old=old,new=sha,
                       url=f"https://github.com/{repo}/pull/{pr}" if pr else "",
                       source_author=authors.setdefault((repo,author),len(authors)+1),
                       title=title,candidates="|".join(files),action=action,op=ATTEMPT.get(pr,""),note=why)


def records(cases, folder):
    for q in cases:
        if q["pr"] not in PR:
            continue
        pr=q["pr"]
        data=json.loads((folder/f"{pr}.json").read_bytes())
        assert data["number"]==pr and data["display_url"]==q["url"]
        assert data["merged"] and data["merge_commit_sha"]==q["new"]
        body=(data["body"] or "").encode()
        yield dict(project=q["project"],pr=pr,url=q["url"],api_merged=1,landing=q["new"],parent=q["old"],
                   head=data["head_sha"],api_base=data["base_sha"],base_same=int(data["base_sha"]==q["old"]),
                   body_bytes=len(body),body_sha256=sha256(body).hexdigest(),
                   normalized_sha256=sha256(body.replace(b"\r",b"")).hexdigest(),
                   merged_at=data["merged_at"],updated_at=data["updated_at"],retrieved="2026-12-26")


def verify():
    with HISTORY.open(encoding="utf-8") as f:
        frame=list(csv.DictReader(f))
    with PUBLIC.open(encoding="utf-8") as f:
        evidence=list(csv.DictReader(f))
    assert Counter(q["project"] for q in frame)=={"of":21,"pd":93}
    assert Counter(int(t["pr"]) for t in evidence)==Counter(list(PR))
    assert len({t["url"] for t in evidence})==len(evidence)
    for t in evidence:
        q,=[q for q in frame if t["url"]==q["url"]]
        assert q["old"]==t["parent"] and q["new"]==t["landing"] and q["pr"]==t["pr"]
        assert t["api_merged"]=="1" and int(t["base_same"])==(t["api_base"]==q["old"])
    for t in frame:
        label=int(t["pr"] or 0)
        assert (t["action"],t["note"])==screened(label,t["date"],t["title"],t["candidates"])
        assert t["op"]==ATTEMPT.get(label,"")
    return {int(t["pr"]):t for t in frame if t["action"]=="attempt"}


def rebuild(path, listings, persist):
    def check(file, data):
        if persist:
            write_csv(file,data)
        with file.open(encoding="utf-8") as f:
            assert list(csv.DictReader(f))==[{k:str(v) for k,v in t.items()} for t in data]
    check(HISTORY,listings)
    if path:
        check(PUBLIC,list(records(listings,path)))
    jobs = verify()
    assert set(jobs) == set(ATTEMPT)
    print("Matched titles",len(listings),"attempts",len(jobs),Counter(t["project"] for t in jobs.values()))


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--metadata",type=Path)
    p.add_argument("--save",action="store_true")
    cli=p.parse_args()
    rebuild(cli.metadata,list(candidates()),cli.save)
