"""Reduce numerical review evidence and CTest landmarks to structured fields.

Point --source at a directory with cub12763.json (ordered GitHub comments),
cccl_jobs_1.json ... cccl_jobs_3.json (GitHub Actions jobs with per_page=100)
and cubCI.json (per-job CTest lines). The latter maps decimal job IDs to
{"lines":[[1-based line,log text],...]}, retaining '100% tests passed out'
and 'Passed' lines matching 'cub.test.device.radix_sort_'. No raw logs,
user names, review text or original timing tables are distributed.
"""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re
from statistics import geometric_mean

from .build import HERE
from .design import read
from .radix_build import PR
from .stats import write_csv

ROOT = "https://github.com/NVIDIA/cccl"
RUN = 45151859883
MERGED = "2026-11-23T13:25:36Z"
IDS = ("7097351859","7097366372","7102515693")


def digest(text):
    return sha256(text.replace("\r","").encode()).hexdigest()


def center(entry):
    value, units = re.match(r"([.\d]+)\s*(ms|us)?",entry).groups()
    return float(value)*(1000 if (units or entry.split()[-1])=="ms" else 1)


def timings(records):
    for member in (0,1):
        identifier=IDS[member]
        note,=[r for r in records if r["url"].endswith("issuecomment-"+identifier)]
        assert note["created_at"]<=note["updated_at"]<MERGED
        assert "A100 80GB PCIe" in note["body"] and PR["old"][:10] in note["body"]
        count=0
        for i,line in enumerate(note["body"].splitlines(),1):
            if not line.startswith("|") or not "2^" in line:
                continue
            vals=[x.strip() for x in line.split("|")[1:-1]]
            if not member:
                vals.insert(1, "I0")
            k,v,o,n,t,a,b,_,outcome=vals
            n=2**int(n.split("^")[-1])
            yield dict(note=identifier,line=i,kind=("keys","pairs")[member],key=k,v=int(v[1:]),o=int(o[1:]),
                       n=n,entropy=t,reported=outcome.split()[-1],affected=int(k in ("I8","I16")),
                       reported_ratio=round(center(b)/center(a),8))
            count+=1
        assert count==(168,320)[member]


def ground_truth(folder):
    raw = json.loads((folder/"cub12763.json").read_text())
    evidence=[]
    for i in IDS:
        r,=[q for q in raw if q["url"].endswith("issuecomment-"+i)]
        assert r["updated_at"]<MERGED
        evidence.append(dict(comment=r["url"],created=r["created_at"],updated=r["updated_at"],
                             digest=digest(r["body"]),head=PR["new"],merged=MERGED))
    jobs=[]
    for i in range(1,4):
        page=json.loads((folder/f"cccl_jobs_{i}.json").read_text())
        assert page["total_count"]==229
        jobs.extend(page["jobs"])
    assert len(jobs)==len({j["id"] for j in jobs})==229
    assert all(j["run_id"]==RUN and j["head_sha"]==PR["new"] for j in jobs)
    assert Counter(j["conclusion"] for j in jobs)=={"success":224,"skipped":5}
    cub = [j for j in jobs if j["name"].startswith("CUB ")]
    assert len(cub)==136 and all(j["conclusion"]=="success" for j in cub)
    logs=json.loads((folder/"cubCI.json").read_text())
    tested = {j["id"]:j for j in cub if "Build" not in j["name"]}
    assert set(map(int,logs))==set(tested) and len(tested)==11
    names=[]
    for key, rec in sorted(tested.items()):
        assert rec["completed_at"]<MERGED
        lines=logs[str(key)]["lines"]
        marks=[(i,re.search(r"100% tests passed out of (\d+)",line)) for i,line in lines]
        (summary,total),=[(i,int(m.group(1))) for i,m in marks if m]
        found={}
        for i,line in lines:
            m=re.search(r"cub\.test\.device\.radix_sort_[.\w]+",line)
            if not m or "Passed" not in line:
                continue
            name=m.group()
            found.setdefault(name,(i,digest(line)))
        match=re.search(r"\] (\w+)\(amd64, (\w+)\)",rec["name"])
        mode,device=match.groups()
        url=f"{ROOT}/actions/runs/{RUN}/job/{key}"
        for name in sorted(found) or [""]:
            i,sha=found.get(name,(None,None))
            names.append(dict(job=key,url=url,mode=mode,gpu=device,completed=rec["completed_at"],
                              conclusion=rec["conclusion"],summary_line=summary,tests_passed=total,
                              target=name,line=i,digest=sha))
    write_csv(HERE/"radix_comments.csv",evidence)
    write_csv(HERE/"radix_jobs.csv",names)
    write_csv(HERE/"radix_public.csv",list(timings(raw)))


def verify():
    jobs=read(HERE/"radix_jobs.csv")
    assert len({x["job"] for x in jobs})==11
    assert all(x["completed"]<MERGED and x["conclusion"]=="success" for x in jobs)
    for mode in ("HostLaunch","DeviceLaunch","GraphCapture"):
        for k in (8,16):
            q={r["job"] for r in jobs if r["mode"]==mode and r["target"].endswith(f".key_bits_{k}")}
            assert len(q)==(5 if mode=="HostLaunch" else 1)
    public=read(HERE/"radix_public.csv")
    counts=Counter(x["reported"] for x in public)
    assert counts=={"FAST":214,"SAME":156,"AMBG":118}
    matched=[x for x in public if x["affected"]=="1"]
    assert len(matched)==208 and all(t["reported"]=="FAST" for t in matched)
    ratios=[float(x["reported_ratio"]) for x in matched]
    assert min(ratios)>0 and max(ratios)<1
    print("CUB",len(jobs),"job rows,",len(matched),"affected",1/geometric_mean(ratios),max(ratios))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--source",type=Path)
    args=p.parse_args()
    if args.source:
        ground_truth(args.source)
    verify()
