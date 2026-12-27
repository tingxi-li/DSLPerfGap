"""M. Full first-parent Triton screen and immutable pairs in InternLM/lmdeploy."""
from argparse import ArgumentParser
from functools import lru_cache
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import subprocess

from .build import HERE
from .design import read
from .stats import write_csv

BASE="https://github.com/InternLM/lmdeploy"
TIP="c0bdd4ca5e0ea25f872e9933db8a83a06b14d528"
SOURCE=Path(os.environ.get("MERGE_DATA","/tmp/merge_study"))/"lmdeploy"
HEAD="lmdeploy/pytorch/kernels/"
CUDA=HEAD+"cuda/"
TESTS="tests/pytorch/kernel/test_"
START="2025-04-01"
STOP="2026-05-01"
MATCH=r"\b(optim|speed|perf|faster|acceler|improv)"
FRAME=HERE/"lm_frame.csv"
PAIRS=HERE/"lm_pairs.csv"
EXCLUDES={3383:"distributed expert parallelism",3419:"FP8 MoE"}
OPS={3356:"expert",3465:"prefill",3510:"decode",3814:"rms",4056:"sample",4140:"fill",4153:"rms",4529:"expert"}
FILES=dict(expert="fused_moe",prefill="flashattention",decode="pagedattention",rms="rms_norm",
           sample="multinomial_sampling",fill="fill_kv_cache")
FIXTURES=dict(FILES,prefill="flash_attention",decode="paged_attention")
SIDES=("old","new")
FIRST={"expert":3356,"rms":3814}


def digest(b):
    return sha256(b if isinstance(b,bytes) else b.encode()).hexdigest()


def git(*args):
    return subprocess.check_output(["git","-C",str(SOURCE),*args])


def prepare(fetch):
    if not SOURCE.exists() and fetch:
        SOURCE.parent.mkdir(exist_ok=True,parents=True)
        subprocess.run(["git","clone","--single-branch","--no-tags","--no-checkout",BASE+".git",str(SOURCE)],
                       check=True)
    if fetch and subprocess.call(["git","-C",str(SOURCE),"cat-file","-e",TIP]):
        git("fetch","--no-tags","origin",TIP)
    assert git("rev-list","--first-parent","--count",TIP).strip()==b"2246"


def screen(api):
    commits=git("log",TIP,"--first-parent","--format=%H%x09%cs%x09%s","--",HEAD).decode().splitlines()
    assert len(commits)==202
    prior={} if api else {int(q["pr"]):q for q in read(FRAME)}
    for j,line in enumerate(reversed(commits)):
        h,date,title=line.split("\t",2)
        if not re.search(MATCH,title,re.I):
            continue
        pr=int(re.search(r"\(#(\d+)\)$",title)[1])
        old=git("rev-parse",h+"^1").decode().strip()
        edits=git("diff","--no-renames","--name-only",old,h,"--",HEAD).decode().splitlines()
        paths=" ".join(sorted(t.removeprefix(HEAD) for t in edits))
        if api:
            x=api[str(pr)]
            assert x["number"]==pr and x["merged"] and x["merge_commit_sha"]==h
            login,merged,body=x["user"],x["merged_at"],digest(x["body"] or "")
        else:
            x=prior[pr]
            login,merged,body=x["account"],x["merged"],x["body_sha"]
        reason="outside time window" if not START<=date<STOP else EXCLUDES.get(pr,"")
        assert bool(reason)==(pr not in OPS)
        yield dict(ordinal=j,date=date,pr=pr,old=old,new=h,url=f"{BASE}/pull/{pr}",account=login,
                   merged=merged,body_sha=body,title_sha=digest(title),edits=paths,include=int(not reason),
                   reason=reason,op=OPS.get(pr,""))


def originals(p,rev):
    name=FILES[OPS[p]]+".py"
    raw={name:git("show",rev+":"+CUDA+name)}
    for key in ("utils","triton_utils"):
        if f"from .{key} ".encode() in raw[name]:
            raw[key+".py"]=git("show",rev+":"+CUDA+key+".py")
    return raw


def fingerprint(files):
    return json.dumps({k:digest(v) for k,v in files.items()},sort_keys=True)


def pairs(frame):
    for t in frame:
        if not t["include"]:
            continue
        p=t["pr"]
        op=OPS[p]
        name=FILES[op]+".py"
        assert t["account"]=="grimoire" and "cuda/"+name in t["edits"].split()
        row={k:t[k] for k in ("pr","op","old","new","account","url","date")}
        row["source"]=CUDA+name
        row["test"]=TESTS+FIXTURES[op]+".py"
        row["test_sha"]=digest(git("show",t["new"]+":"+row["test"]))
        row["test_url"]=BASE+"/blob/"+t["new"]+"/"+row["test"]
        for side in SIDES:
            raw=originals(p,t[side])
            row[side+"_kernel"]=digest(raw[name])
            row[side+"_files"]=fingerprint(raw)
            row[side+"_url"]=BASE+"/blob/"+row[side]+"/"+row["source"]
        assert row["old_kernel"]!=row["new_kernel"]
        yield row


@lru_cache(maxsize=1)
def revisions():
    x=read(FRAME)
    assert len(x)==len(set(q["pr"] for q in x))==44
    chosen={int(q["pr"]):q for q in x if int(q["include"])}
    records={int(q["pr"]):q for q in read(PAIRS)}
    assert chosen.keys()==records.keys()==OPS.keys()
    for p,r in records.items():
        assert all(r[k]==chosen[p][k] for k in ("old","new","url","account","op"))
        assert r["op"]==OPS[p] and r["account"]=="grimoire"
        for side in SIDES:
            assert json.loads(r[side+"_files"])[FILES[r["op"]]+".py"]==r[side+"_kernel"]
    return records


def check(write=False,fetch=False,public=None):
    prepare(fetch)
    assert not write or public
    frame=list(screen(json.loads(public.read_text()) if public else {}))
    for path,rows in ((FRAME,frame),(PAIRS,list(pairs(frame)))):
        if write:
            write_csv(path,rows)
        assert read(path)==[{k:str(v) for k,v in t.items()} for t in rows]
    print("M",len(frame),"subject matches",len(revisions()),"selected",len(set(OPS.values())),"operators")


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("--fetch",action="store_true")
    p.add_argument("--public",type=Path)
    p.add_argument("--write",action="store_true")
    check(**vars(p.parse_args()))
