"""Hold the compiler commands fixed and compare llama.cpp operator cubins.

Build only the named CUDA unit and the linked argsort fallback for top-k.
Keep other translation units and the full tree exclusion separate.
"""
import argparse
from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path
import shlex
import subprocess
import tarfile
from tempfile import TemporaryDirectory

from .build import HERE,RESULTS
from .clean_code import sections,package
from .design import read
from .graph_report import ROOT
from .later_lineage import compare,compact,git,sha
from .stats import write_csv

RECORD=HERE/"later_lineage_ggml.csv"
CHUNKS=HERE/"later_lineage_cuda.csv"
ARMS=("measured","rebuild","review")


def units(op):
    return [op]+(["argsort"] if op=="top-k" else [])


def text(path):
    raw=path.read_bytes()
    h=[(sha256(k).hexdigest(),sha256(b).hexdigest()) for k,b in sections(raw)]
    assert h
    outputs=[]
    with TemporaryDirectory() as tmp:
        subprocess.run(["cuobjdump","--extract-elf","all",str(path.resolve())],
                       check=True,cwd=tmp,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
        for i,lib in enumerate(sorted(Path(tmp).glob("*.cubin"))):
            blob=lib.read_bytes()
            assert int.from_bytes(blob[18:20],"little")==190 and blob[48]==80
            for j,(name,code) in enumerate(sections(blob)):
                assert name.startswith(b".text") and len(code)%16==0
                outputs.append(dict(cubin=i,index=j,arch=80,symbol=sha256(name).hexdigest(),
                                    text=sha256(code).hexdigest(),size=len(code)))
    assert outputs
    return dict(host=sha(compact(h)),binary=sha256(raw).hexdigest(),size=len(raw),sections=len(outputs)),outputs


def commands(root,ref):
    from .ggml_build import INCLUDE,CCCL
    pr=int(ref["pr"])
    assert ref["cccl"]==CCCL and ref["arch"]=="80"
    assert git(INCLUDE,"rev-parse","HEAD").decode().strip()==CCCL
    assert not git(INCLUDE,"status","--porcelain")
    names=["ggml-cuda",*units(ref["operation"])]
    if pr==33137:
        names.append("internal-ops")
    data=json.loads((root/"build/compile_commands.json").read_text())
    cmds={name:shlex.split(next(t["command"] for t in data if t["file"].endswith("/"+name+".cu")))
          for name in names}
    norm=" ".join(shlex.join(v).replace(str(root),"$BUILD").replace(str(INCLUDE),"$CCCL")
                  for v in cmds.values())
    assert sha(norm)==ref["commands"] and all(Path(x[0]).name=="nvcc" and "-c" in x for x in cmds.values())
    return cmds


def collect(target):
    from .ggml_build import folder,SOURCE
    assert not (target/RECORD.name).exists() and not (target/CHUNKS.name).exists()
    fixed={(x["pr"],x["side"]):x for x in read(RESULTS/"ggml_build.csv")}
    records,parts=[],[]
    env={k:v for k,v in os.environ.items() if k not in ("CPATH","CPLUS_INCLUDE_PATH")}
    env["CUDA_VISIBLE_DEVICES"]=""
    for t in compare():
        if t["frame"]!="I":
            continue
        p=t["pr"]
        for side,branch in (("old","ancestor"),("new","head")):
            root=folder(int(p),side)
            ref=fixed[p,side]
            assert ref["sha"]==t[side] and t["op"]==ref["operation"]
            cmds=commands(root,ref)
            meta,linked=package(root,"row.so")
            assert meta["binary"]==ref["library"]
            live=Counter((x["symbol"],x["text"],x["size"]) for x in linked)
            print(p,side,flush=True)
            with TemporaryDirectory() as home:
                dst=Path(home)/"review"
                dst.mkdir()
                ar=Path(home)/"src.tar"
                with ar.open("wb") as f:
                    subprocess.run(["git","-C",SOURCE,"archive",t[branch],"ggml"],check=True,stdout=f)
                with tarfile.open(ar) as f:
                    f.extractall(dst,filter="data")
                for unit in units(t["op"]):
                    args=cmds[unit]
                    obj=root/"build"/args[args.index("-o")+1]
                    for arm in ARMS:
                        out=obj
                        revision=t[branch if arm=="review" else side]
                        record=dict(pr=p,op=t["op"],side=side,unit=unit,arm=arm)
                        core=dict(**record,revision=revision,library=ref["library"],commands=ref["commands"])
                        if arm!="measured":
                            out=Path(home)/(arm+".o")
                            cmd=[x.replace(str(root),str(dst)) if arm=="review" else x for x in args]
                            cmd[cmd.index("-o")+1]=str(out)
                            job=subprocess.run(cmd,cwd=root/"build",env=env,capture_output=True)
                            if job.returncode:
                                if arm!="review":
                                    raise RuntimeError(job.stderr.decode()[:800])
                                print("unavailable",p,side,unit,job.stderr.decode()[:240],flush=True)
                                records.append(dict(**core,ok=0,diagnostic=sha256(job.stderr).hexdigest()))
                                continue
                        body,code=text(out)
                        records.append(dict(**core,ok=1,**body))
                        for section in code:
                            key=(section["symbol"],section["text"],section["size"])
                            available=int(live[key]>0)
                            if arm=="measured":
                                assert available,(p,side,unit,section["index"])
                            parts.append(dict(**record,**section,linked=available))
    for name,values in ((RECORD,records),(CHUNKS,parts)):
        write_csv(target/name.name,values)
        print(name.name,len(values))


def verify_text(root=HERE):
    refs={(t["pr"],t["side"]):t for t in read(RESULTS/"ggml_build.csv")}
    observed=read(root/RECORD.name)
    index={(x["pr"],x["side"],x["unit"],x["arm"]):x for x in observed}
    assert len(index)==len(observed)==60
    parts={}
    for s in read(root/CHUNKS.name):
        k=(s["pr"],s["side"],s["unit"],s["arm"])
        assert s["op"]==index[k]["op"] and s["arch"]=="80"
        assert all(len(s[f])==64 for f in ("symbol","text")) and int(s["size"])>0 and int(s["size"])%16==0
        parts.setdefault(k,[]).append(s)
    out=[]
    for t in compare():
        if t["frame"]!="I":
            continue
        p=t["pr"]
        for side,role in (("old","ancestor"),("new","head")):
            ref=refs[p,side]
            for name in units(t["op"]):
                signatures={}
                hosts={}
                for arm in ARMS:
                    k=(p,side,name,arm)
                    x=index.pop(k)
                    assert x["revision"]==t[role if arm=="review" else side]
                    assert all(x[j]==ref[j] for j in ("commands","library")) and x["op"]==t["op"]
                    if x["ok"]!="1":
                        assert x["ok"]=="0" and arm=="review" and len(x["diagnostic"])==64
                        continue
                    z=parts.pop(k)
                    assert len(z)==int(x["sections"]) and len(z)==len({(q["cubin"],q["index"]) for q in z})
                    assert int(x["size"])>0 and len(x["binary"])==len(x["host"])==64
                    assert all(q["linked"] in ("0","1") and (arm=="review" or q["linked"]=="1") for q in z)
                    hosts[arm]=x["host"]
                    signatures[arm]=[(q["cubin"],q["index"],q["symbol"],q["size"],q["text"]) for q in z]
                actual=signatures["measured"]
                assert actual==signatures["rebuild"]
                row=dict(pr=p,op=t["op"],side=side,unit=name,sections=len(actual),
                         size=sum(int(x[3]) for x in actual),clean_host=int(hosts["measured"]==hosts["rebuild"]),
                         available=int("review" in signatures))
                if row["available"]:
                    other=signatures["review"]
                    same=Counter(x[2:] for x in actual)&Counter(x[2:] for x in other)
                    row.update(same_host=int(hosts["measured"]==hosts["review"]),
                               review_sections=len(other),shared=same.total(),same_device=int(actual==other))
                out.append(row)
    assert not index and not parts and len(out)==20
    return out


def main(dest=ROOT):
    out=verify_text()
    write_csv(dest/"later_lineage_operators.csv",out)
    print(len(out),"operator objects",sum(q["sections"] for q in out),"linked sections")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collect",type=Path,help="output directory, use original shared cache")
    args=parser.parse_args()
    if args.collect:
        collect(args.collect)
    else:
        main()
