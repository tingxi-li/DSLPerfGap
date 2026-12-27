"""Verify every launched symbol and SM80 instruction section against a fresh build."""
import argparse
import gzip
import json
import re
import struct
import subprocess
import tempfile
from pathlib import Path

from .design import CACHE, RESULTS, CASES, read, sha, write


def sections(lib):
    buf=lib.read_bytes()
    assert buf[:6]==b"\x7fELF\x02\x01"
    machine=struct.unpack_from("<H",buf,18)[0]
    if lib.suffix==".cubin":
        assert machine==190 and (struct.unpack_from("<I",buf,48)[0]&255)==80
    else:
        assert machine==62
    base=struct.unpack_from("<Q",buf,40)[0]
    stride,l,strings=struct.unpack_from("<HHH",buf,58)
    assert stride==64 and 0<strings<l

    def header(i):
        return struct.unpack_from("<IIQQQQIIQQ",buf,base+i*stride)

    pos=header(strings)[4]
    for i in range(l):
        n,kind,flags,_,start,size,*_=header(i)
        if kind==1 and size and flags&4:
            key=buf[pos+n:buf.index(b"\0",pos+n)].decode()
            assert start+size<=len(buf)
            yield key,buf[start:start+size]


def analyze(lib,inspect=False):
    host=dict(sections(lib))[".text"]
    device={}
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run(["cuobjdump","-xelf","all",str(lib.resolve())],cwd=tmp,
                       check=True,stdout=subprocess.PIPE)
        for binfile in sorted(Path(tmp).glob("*.cubin")):
            for name,payload in sections(binfile):
                assert name.startswith(".text.") and len(payload)%16==0
                key=name[6:]
                assert key not in device
                device[key]=dict(size=len(payload),code=sha(payload))
    assert device
    if inspect:
        text=subprocess.check_output(["cuobjdump","-sass",str(lib)],text=True)
        seen=set()
        for r in text.split("Function : ")[1:]:
            fn=r.splitlines()[0].strip()
            assert fn not in seen
            seen.add(fn)
            has_probe="SMID" in r
            assert has_probe==(lib.stem=="probe"), (lib,fn)
            device[fn].update(reads_smid=int(has_probe),shuffle=int("SHFL." in r),
                              atomic=int(bool(re.search(r"\b(?:ATOM\w*|RED)\.",r))),
                              fence=int("MEMBAR." in r), barrier=int("BAR.SYNC" in r))
        assert seen==set(device)
    return sha(host),device


def observed(k):
    with gzip.open(RESULTS/"raw"/f"{k}-3.jsonl.gz","rt") as f:
        rows=[json.loads(line) for line in f]
    symbols={node["kernel"] for t in rows if t["kind"]=="test" for node in t.get("nodes",[]) if node["kind"]==0}
    return rows[1]["build"]["files"],symbols


def compare(first,second,out):
    assert first.resolve()!=second.resolve()
    summary=[]
    functions=[]
    for k in CASES:
        measured=first/"native"/k
        rebuilt=second/"native"/k
        files,symbols=observed(k)
        for file,h in files.items():
            assert sha(measured/file)==h
        generated=[fn for fn in files if fn.endswith((".cu",".py",".tir"))]
        matches=[sha(rebuilt/f)==files[f] for f in generated]
        assert sha(rebuilt/"operator.cu")==files["operator.cu"]
        for unit in ("timer","probe"):
            filename=unit+".so"
            host,orig=analyze(measured/filename,True)
            host2,fresh=analyze(rebuilt/filename)
            assert set(orig)==set(fresh) and symbols<=set(orig)
            for fn,v in sorted(orig.items()):
                functions.append(dict(case=k,variant=unit,kernel=fn,launched=int(fn in symbols),**v,
                                      rebuild=fresh[fn]["code"]))
            summary.append(dict(case=k,variant=unit,source=files["operator.cu"],files=len(generated),
                                sources_equal=sum(matches),full=files[filename],new_full=sha(rebuilt/filename),
                                host=host,rebuild_host=host2,sections=len(orig),seen=len(symbols),
                                same=sum(v["code"]==fresh[fn]["code"] for fn,v in orig.items())))
        print("Checked",k,len(symbols),flush=True)
    write(out/"objects.csv",summary)
    write(out/"sections.csv",functions)
    verify(out)


def verify(out):
    objects=read(out/"objects.csv")
    functions=read(out/"sections.csv")
    assert {(v["case"],v["variant"]) for v in objects}=={(k,u) for k in CASES for u in ("probe","timer")}
    for row in objects:
        k,u=row["case"],row["variant"]
        files,names=observed(k)
        assert row["source"]==files["operator.cu"] and row["full"]==files[u+".so"]
        group=[v for v in functions if (k,u)==(v["case"],v["variant"])]
        assert len(group)==int(row["sections"])==int(row["same"])
        assert all(v["code"]==v["rebuild"] and int(v["reads_smid"])==int(u=="probe") for v in group)
        assert {v["kernel"] for v in group if v["launched"]=="1"}==names
    print("Identical device sections",len(functions),"host text",sum(x["host"]==x["rebuild_host"] for x in objects),
          "whole files",sum(x["full"]==x["new_full"] for x in objects), "out of",len(objects))


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--second",type=Path)
    ap.add_argument("--out",type=Path,default=RESULTS/"build")
    args=ap.parse_args()
    if args.second:
        compare(CACHE,args.second,args.out)
    else:
        verify(args.out)
