"""Actual CUDA correctness inputs from observed public Actions job steps."""
from argparse import ArgumentParser
from collections import Counter
from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory

from .build import HERE
from .design import read
from .ggml_frame import SOURCE
from .stats import write_csv

TOP=28713
RMS=33137
LOGS={TOP:(37794678453,113406468120,"Tesla T4",18487),
      RMS:(45852553903,140022413127,"NVIDIA GB10",22041)}
MERGE="3761cdc66e2c062ca397e4942d94dc8f2caff7ca"
BASE="fc9ce6b9d52a8504edcb262abc92737c2289f96c"
FIELDS=("n","m","y","z","k","ties","inf","view","inplace","eps")
FILES=("heads","runs","jobs","logs","inputs","sources")


def population():
    records={x["url"]:{k:x[k] for k in ("frame","pr","new","api_merged")} for x in read(HERE/"review_claims.csv")}
    for x in read(HERE/"replication.csv"):
        if x["include"]=="1":
            records[x["url"]]=dict(frame="F",pr=x["pr"],new=x["after"],api_merged="1",head=x["head"])
    assert len(records)==55
    return records


def inventory(raw):
    heads,runs,jobs=[],[],[]
    records=population()
    for p in raw:
        url=p["url"]
        repo="/".join(url.split("/")[3:5])
        links="https://github.com/"+repo+"/actions/runs/"
        nr=p["number"]
        r=records[url]
        assert int(r["pr"])==nr and int(r["api_merged"])==p["merged"]
        if p["merged"]:
            assert r["new"]==p["merge_commit_sha"]
        assert r.get("head",p["head_sha"])==p["head_sha"]
        heads.append(dict(frame=r["frame"],pr=nr,url=url,head=p["head_sha"],landing=r["new"],
                          merged_at=p["merged_at"],n_runs=len(p["runs"]),
                          success=sum(v["conclusion"]=="success" for v in p["runs"])))
        for w in p["runs"]:
            rid=w["id"]
            link=links+str(rid)
            runs.append(dict(pr=nr,run_id=rid,name=w["name"],status=w["status"],conclusion=w["conclusion"],
                             n_jobs=len(w["jobs"]),url=link))
            for j in w["jobs"]:
                assert j["run_id"]==rid
                steps=j.get("steps")
                query=lambda name: any(t["name"]==name and t["conclusion"]=="success" for t in steps or [])
                jobs.append(dict(pr=nr,run_id=rid,job_id=j["id"],name=j["name"],status=j["status"],
                                 conclusion=j["conclusion"],n_steps=len(steps) if steps is not None else None,
                                 test=int(query("Test")),build=int(query("Build with CMake")),
                                 url=link+"/job/"+str(j["id"])))
    return dict(heads=heads,runs=runs,jobs=jobs)


def select(text,p):
    device,total=LOGS[p][2:]
    for line,z in enumerate(re.sub(r"\x1b\[[\d;]*m","",text).split("\n"),1):
        if (any(t in z for t in ("Backend 1/2:","Backend 2/2:","Device description: "+device,
                                 f"{total}/{total}","timeout 3600 ./bin/test-backend-ops"))
            or (p==RMS and " RMS_NORM(" in z)
            or (p==TOP and ("TOP_K(" in z or MERGE in z or "HEAD is now at 3761cdc" in z))):
            yield line,z


def parsed(p,lines,head):
    rid,j,device,total=LOGS[p]
    def find(pat):
        (line,t),=[(index,value) for index,value in lines if pat in value]
        return line,t
    start,cmd=find("timeout 3600 ./bin/test-backend-ops")
    assert cmd.endswith("./bin/test-backend-ops -j 2")
    cuda,_=find("Backend 1/2: CUDA0")
    gpu,_=find("Device description: "+device)
    end,finish=find(f"{total}/{total} tests passed")
    cpu,_=find("Backend 2/2: CPU")
    assert start<cuda<gpu<end<cpu
    assert datetime.fromisoformat(finish.split()[0])<datetime.fromisoformat(head["merged_at"])
    checkout=parent=""
    if p==TOP:
        assert find("HEAD is now at 3761cdc Merge "+head["head"]+" into "+BASE)[0]<start
        assert find(MERGE)[0]<start
        checkout,parent=MERGE,BASE
    digest=sha256(json.dumps(lines,separators=(",",":"),ensure_ascii=False).encode()).hexdigest()
    obs=[]
    for i,v in lines:
        if not gpu<i<end:
            continue
        t=v.split(maxsplit=1)[1].strip()
        left=r"\(type=(\w+),ne=\[(\d+),(\d+),(\d+),(\d+)\],"
        if p==TOP:
            a=re.fullmatch("TOP_K"+left+r"k=(\d+),ties=(\d)(,inf=1)?\): OK",t)
            assert a,t
            dt,n,m,y,z,k,ties,inf=a.groups()
            view=inplace=0
            inf=int(bool(inf))
            eps=""
        else:
            a=re.fullmatch("RMS_NORM"+left+r"v=([01]),eps=([\d.]+),inplace=([01])\): OK",t)
            assert a,t
            dt,n,m,y,z,view,eps,inplace=a.groups()
            k=ties=inf=0
        obs.append(dict(pr=p,job_id=j,line=i,record=len(obs),dtype=dt,n=n,m=m,y=y,z=z,k=k,ties=ties,
                        inf=inf,view=view,inplace=inplace,eps=eps,passed=1))
    assert len(obs)==(533 if p==TOP else 121)
    info=dict(pr=p,run_id=rid,job_id=j,device=device,test_line=start,cuda_line=cuda,
              first=obs[0]["line"],last=obs[-1]["line"],end=end,finished=finish.split()[0],
              backend_passed=total,rows=len(obs),checkout=checkout,base=parent,projection_sha256=digest)
    return info,obs


def sources(tables):
    def git(*args):
        return subprocess.check_output(["git","-C",str(SOURCE),*args],text=True).strip()
    for p in LOGS:
        item,=[x for x in tables["heads"] if int(x["pr"])==p]
        if p==TOP:
            tree=git("merge-tree","--write-tree",BASE,item["head"])
            changed=set(git("diff","--name-only",tree,item["landing"]).splitlines())
            assert changed=={"conversion/gemma.py","src/models/dflash.cpp"}
        else:
            tree=git("rev-parse",item["head"]+"^{tree}")
        paths=[".github/workflows/ci-self-hosted-cuda.yml","ci/run.sh","tests/test-backend-ops.cpp"]
        paths+=["ggml/src/ggml-cuda/"+name for name in (
            ("top-k.cu","argsort.cu","argsort.cuh","ggml-cuda.cu") if p==TOP else ("norm.cu",))]
        for name in paths:
            left=git("rev-parse",tree+":"+name)
            right=git("rev-parse",item["landing"]+":"+name)
            yield dict(pr=p,source="reconstructed" if p==TOP else "head",tree=tree,
                       path=name,source_blob=left,landed_blob=right,same=int(left==right))


def verify(tables):
    h,r,j,s,v,b=[tables[k] for k in FILES]
    assert [len(tables[k]) for k in FILES]==[55,25,64,2,654,11]
    records=population()
    assert set(x["url"] for x in h)==set(records)
    assert len({x["pr"] for x in h})==55 and len({x["run_id"] for x in r})==25
    assert len({x["job_id"] for x in j})==64
    for x in h:
        d=records[x["url"]]
        assert (x["frame"],x["pr"],x["landing"])==(d["frame"],d["pr"],d["new"])
        assert re.fullmatch("[0-9a-f]{40}",x["head"]) and x["head"]==d.get("head",x["head"])
        runs=[z for z in r if z["pr"]==x["pr"]]
        assert len(runs)==int(x["n_runs"])<=100
        assert int(x["success"])==sum(z["conclusion"]=="success" for z in runs)
        for run in runs:
            assert run["url"]==x["url"].split("/pull/")[0]+"/actions/runs/"+run["run_id"]
            jobs=[q for q in j if q["run_id"]==run["run_id"]]
            assert len(jobs)==int(run["n_jobs"])
            for job in jobs:
                assert job["pr"]==x["pr"] and job["url"]==run["url"]+"/job/"+job["job_id"]
    assert {int(x["pr"]) for x in j if x["name"]=="gpu-cuda" and x["test"]=="1"}==set(LOGS)
    for p,(rid,jid,device,total) in LOGS.items():
        y,=[x for x in s if int(x["pr"])==p]
        job,=[x for x in j if int(x["job_id"])==jid]
        assert int(job["run_id"])==rid and int(job["pr"])==p and job["conclusion"]=="success"
        assert int(y["run_id"])==rid and int(y["job_id"])==jid
        assert y["device"]==device and int(y["backend_passed"])==total
        assert y["checkout"]==(MERGE if p==TOP else "") and y["base"]==(BASE if p==TOP else "")
        t,=[x["merged_at"] for x in h if int(x["pr"])==p]
        assert datetime.fromisoformat(y["finished"])<datetime.fromisoformat(t)
        q=[z for z in v if int(z["pr"])==p]
        assert len(q)==int(y["rows"]) and int(y["first"])==int(q[0]["line"]) and int(y["last"])==int(q[-1]["line"])
        assert [int(x["line"]) for x in q]==sorted({int(x["line"]) for x in q})
        assert [int(x["record"]) for x in q]==list(range(len(q)))
        assert all(int(x["job_id"])==jid and x["passed"]=="1" for x in q)
        assert Counter(x["dtype"] for x in q)==({"f32":533} if p==TOP else {"f32":61,"bf16":60})
        d=[x for x in b if int(x["pr"])==p]
        assert len({x["tree"] for x in d})==1 and len(d)==(7 if p==TOP else 4)
        for z in d:
            assert int(z["same"])==(z["source_blob"]==z["landed_blob"])
        if p==TOP:
            assert all(int(z["same"]) for z in d)
        else:
            assert any(z["same"]=="0" for z in d)
    return v


def read_all():
    return {name:read(HERE/f"suite_{name}.csv") for name in FILES}


def main():
    cli=ArgumentParser()
    cli.add_argument("--input",type=Path,help="Snapshot directory with ci55.json, logs or line projections")
    cli.add_argument("--publish",action="store_true")
    args=cli.parse_args()
    if args.input:
        tables=inventory(json.loads((args.input/"ci55.json").read_text()))
        tables.update(logs=[],inputs=[])
        for p,(_,j,*_) in LOGS.items():
            full=args.input/f"{j}.log"
            proj=args.input/f"topkci{j}.json"
            lines=list(select(full.read_text(),p)) if full.is_file() else json.loads(proj.read_text())
            item,=[x for x in tables["heads"] if x["pr"]==p]
            info,rows=parsed(p,lines,item)
            tables["logs"].append(info)
            tables["inputs"]+=rows
        tables["sources"]=list(sources(tables))
        with TemporaryDirectory() as tmp:
            for k in FILES:
                write_csv(Path(tmp)/f"suite_{k}.csv",tables[k])
            verify({k:read(Path(tmp)/f"suite_{k}.csv") for k in FILES})
            for k in FILES:
                name=f"suite_{k}.csv"
                raw=(Path(tmp)/name).read_bytes()
                if args.publish:
                    (HERE/name).write_bytes(raw)
                else:
                    assert (HERE/name).read_bytes()==raw
    elif args.publish:
        cli.error("--input is required with --publish")
    tables=read_all()
    verify(tables)
    print("Actions head records, workflows, jobs, numerical input records",
          *[len(tables[k]) for k in ("heads","runs","jobs","inputs")])


if __name__=="__main__":
    main()
