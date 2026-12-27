"""K. First-parent screen of the PyTorch tree shipped with our fixed runtime."""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import subprocess

from .aten_extract import (FOLDER,FILES,SELECT,original_path,source_files)
from .build import HERE
from .design import read
from .stats import write_csv

PROJECT="https://github.com/pytorch/pytorch"
SOURCE=Path(os.environ.get("MERGE_DATA","/tmp/merge_study"))/"pytorch"
TIP="a1cb3cc05d46d198467bebbb6e8fba50a325d4e7"
START="2020-01-01"
MATCH=(r"optimi[sz](?!ers?\b)|\bperf\b|perfor[mn]|improv|\bfast(?:er|path)?\b|"
       r"speed|vectori[sz]|latency|throughput|accelerat|\bcoalesc|\bwarp\b|\btune")
# 'perfor[n]' also catches the GroupNorm subject's historical typo.
TARGETS=set(FILES.values())|{"PersistentSoftmax.cuh"}
FRAME=HERE/"aten_frame.csv"
INDEX=HERE/"aten_revisions.csv"
FLOW=HERE/"aten_flow.csv"
EXCLUDE={
    149076:"other platform",
    148605:"derivative only",150625:"derivative only",145866:"derivative only",
    111488:"derivative only",111021:"derivative only",104441:"derivative only",
    87635:"derivative only",87814:"derivative only",87445:"derivative only",68238:"derivative only",
    38945:"numerical accuracy",54921:"numerical accuracy",59987:"numerical accuracy",
    28204:"introduces GroupNorm CUDA file; previous route outside named pair",
    36485:"reverted and replaced by 38557",
}


def git(*args,stdin=None):
    return subprocess.check_output(["git","-C",SOURCE,*args],input=stdin)


def digest(s):
    return sha256(s if isinstance(s,bytes) else s.encode()).hexdigest()


def init(fetch):
    if fetch and not SOURCE.exists():
        SOURCE.mkdir(parents=True)
        git("init","-q")
        git("remote","add","origin",PROJECT+".git")
        git("config","remote.origin.promisor","true")
        git("config","remote.origin.partialclonefilter","tree:0")
    assert SOURCE.is_dir()
    if fetch:
        git("-c","pack.threads=2","fetch","-q","--filter=tree:0","--no-tags","origin",TIP)
    assert git("rev-parse",TIP+"^{commit}").decode().strip()==TIP


def batch(keys):
    return ("\n".join(keys)+"\n").encode()


def objects(keys,kind,fetch):
    for k in range(0,len(keys),480):
        subset=keys[k:k+480]
        if fetch:
            git("-c","fetch.negotiationAlgorithm=noop","fetch","-q","--no-tags","--no-write-fetch-head",
                "--recurse-submodules=no","--filter=tree:0","--stdin","origin",stdin=batch(subset))
        stream=git("cat-file","--batch",stdin=batch(subset))
        pos=0
        for key in subset:
            line=stream.index(b"\n",pos)
            oid,actual,size=stream[pos:line].split()
            assert oid.decode()==key and actual.decode()==kind
            stop=line+1+int(size)
            yield key,stream[line+1:stop]
            pos=stop+1
        assert pos==len(stream)


def entries(obj):
    pos=0
    while pos<len(obj):
        end=obj.index(b"\0",pos)
        raw=obj[pos:end].split(b" ",1)[1]
        yield raw.decode("utf-8",errors="surrogateescape"),obj[end+1:end+21].hex()
        pos=end+21
    assert pos==len(obj)


def classify(pr,title,changes):
    if not TARGETS.intersection(changes):
        return "scope","other path"
    if re.match("revert",title,re.I):
        return "exclude","revert or reapplication via revert"
    assert pr in SELECT or pr in EXCLUDE,(pr,title)
    if pr in EXCLUDE:
        return "exclude",EXCLUDE[pr]
    assert all(changes[FILES[SELECT[pr]]])
    return "include","forward implementation"


def history(fetch):
    raw=git("log","--first-parent","--format=%H%x00%P%x00%cs%x00%s",TIP)
    rows=[line.decode("utf-8",errors="replace").split("\0") for line in raw.split(b"\n") if line]
    recent=[x for x in rows if x[2]>=START]
    positive=[x for x in recent if re.search(MATCH,x[3],re.I)]
    ids=sorted({k for oid,p,_,_ in positive for k in (oid,p.split()[0])})
    commits=dict(objects(ids,"commit",False))
    trees={k:v.split(b"\n",1)[0][5:].decode() for k,v in commits.items()}
    # Level-order fetch reads only trees on this path in a treeless clone.
    for token in (*FOLDER.split("/"),None):
        slots=sorted(set(trees.values()))
        links={k:dict(entries(v)) for k,v in objects(slots,"tree",fetch)}
        if token:
            trees={k:links[v][token] for k,v in trees.items()}
    ledger=[]
    authors={}
    for oid,parents,date,title in positive:
        parent=parents.split()[0]
        if trees[oid]==trees[parent]:
            continue
        a,b=links[trees[parent]],links[trees[oid]]
        changes={name:[a.get(name),b.get(name)] for name in sorted(a.keys()|b.keys()) if a.get(name)!=b.get(name)}
        text=commits[oid].decode("utf-8",errors="replace")
        ids=re.findall(r"(?i)Pull Request resolved: https://github.com/pytorch/pytorch/pull/(\d+)",text)
        if not ids:
            ids=re.findall(r"\(#(\d+)\)",title)
        pr=int(ids[-1]) if ids else 0
        action,reason=classify(pr,title,changes)
        author=re.search(r"(?m)^author (.*?) <",text)[1]
        ledger.append(dict(ordinal=len(ledger),new=oid,old=parent,date=date,pr=pr or "",
                           url=PROJECT+"/pull/"+str(pr) if pr else PROJECT+"/commit/"+oid,
                           author=authors.setdefault(author,len(authors)+1),title_hash=digest(title),
                           changes=json.dumps(changes,sort_keys=True),scope=int(action!="scope"),
                           inplace=int(any(name.endswith((".cu",".cuh")) and all(v) for name,v in changes.items())),
                           action=action,reason=reason))
    live=sorted((r for r in ledger if r["action"]=="include"),key=lambda r:r["pr"])
    assert [r["pr"] for r in live]==sorted(SELECT)
    counts=dict(commits=len(rows),since_cut=len(recent),subject=len(positive),directory=len(ledger),
                in_place=sum(t["inplace"] for t in ledger),scope=sum(t["scope"] for t in ledger),
                changes=len(live),authors=len({r["author"] for r in live}),paths=len(set(FILES.values())))
    return ledger,live,[dict(tip=TIP,cut=START,**counts)]


def blob(sha,name):
    return git("show",sha+":"+original_path(name))


def read_files(pr,sha):
    key=FILES[SELECT[pr]]
    src=blob(sha,key)
    return {k:(src if k==key else blob(sha,k)) for k in source_files(pr,src.decode())}


def material(live):
    for z in live:
        pr=z["pr"]
        q={k:z[k] for k in ("pr","date","author","old","new","url")}
        name=FILES[SELECT[pr]]
        q.update(op=SELECT[pr],path=name)
        for side in ("old","new"):
            content=read_files(pr,z[side])
            q[side+"_source"]=digest(content[name])
            q[side+"_files"]=json.dumps({k:digest(v) for k,v in content.items()},sort_keys=True)
            q[side+"_url"]=PROJECT+"/blob/"+z[side]+"/"+original_path(name)
        assert q["old_source"]!=q["new_source"]
        yield q


def revisions():
    rows={int(x["pr"]):x for x in read(INDEX)}
    assert {k:v["op"] for k,v in rows.items()}==SELECT
    return rows


def checked(write=False,fetch=False):
    init(fetch)
    if fetch or write:
        ledger,live,counts=history(fetch)
        rows=list(material(live))
        for path,table in ((FRAME,ledger),(INDEX,rows),(FLOW,counts)):
            if write:
                write_csv(path,table)
            assert read(path)==[{k:str(v) for k,v in r.items()} for r in table]
        print(counts[0])
    for pr,row in revisions().items():
        assert git("rev-parse",row["new"]+"^1").decode().strip()==row["old"]
        for side in ("old","new"):
            files=read_files(pr,row[side])
            assert {k:digest(v) for k,v in files.items()}==json.loads(row[side+"_files"])
    print("ATen sources",len(SELECT))


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("--record",action="store_true")
    p.add_argument("--fetch",action="store_true")
    args=p.parse_args()
    checked(args.record,args.fetch)
