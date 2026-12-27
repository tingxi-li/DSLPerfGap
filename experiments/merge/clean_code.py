"""Check reproducibility of the host and SM80 text in the A build, without CUDA execution."""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
from pathlib import Path
import struct
import subprocess
from tempfile import TemporaryDirectory

from .build import CACHE,NATIVE,RESULTS
from .design import read
from .graph_report import ROOT,by
from .stats import write_csv

RECORD="clean_code.csv"
SIZES="clean_sizes.csv"


def sha(x):
    return sha256(x).hexdigest()


def sections(blob):
    assert blob[:6]==b"\x7fELF\x02\x01"  # ELF64 little endian
    offset,=struct.unpack_from("<Q",blob,40)
    stride,count,strings=struct.unpack_from("<HHH",blob,58)
    assert stride==64 and 0<strings<count
    def hdr(i):
        return struct.unpack_from("<IIQQQQIIQQ",blob,offset+i*stride)
    start=hdr(strings)[4]
    for i in range(count):
        name,typ,flags,_,loc,size,_,_,_,_=hdr(i)
        if typ!=1 or size==0 or (flags&4)==0:
            continue
        pos=start+name
        key=blob[pos:blob.index(0,pos)]
        assert loc+size<=len(blob)
        yield key,blob[loc:loc+size]


def package(base,relative,empty_link_images=None):
    so=base/relative
    host=so.read_bytes()
    assert struct.unpack_from("<H",host,18)[0]==62
    x,=[text for name,text in sections(host) if name==b".text"]
    info=dict(size=len(host),binary=sha(host),host=sha(x),host_size=len(x))
    outputs=[]
    with TemporaryDirectory() as user:
        task=subprocess.run(["cuobjdump","--extract-elf","all",str(so.resolve())],
                            cwd=user,stderr=subprocess.STDOUT,stdout=subprocess.PIPE)
        if task.returncode:
            if b"does not contain device code" in task.stdout:
                assert b".nv_fatbin" not in host
                return info,outputs
            raise RuntimeError(task.stdout.decode(errors="replace"))
        for i,lib in enumerate(sorted(Path(user).glob("*.cubin"))):
            blob=lib.read_bytes()
            assert struct.unpack_from("<H",blob,18)[0]==190
            arch=struct.unpack_from("<I",blob,48)[0]&255
            # The native CUB test harness links in an extra .sm_52 ELF
            # without executable sections. Never drop nonempty code.
            if arch==52 and empty_link_images is not None:
                assert not list(sections(blob)), (so,arch)
                empty_link_images.append(i)
                continue
            assert arch==80,(so,arch)
            for j,(name,code) in enumerate(sections(blob)):
                assert name.startswith(b".text") and len(code)%16==0
                outputs.append(dict(cubin=i,index=j,arch=arch,symbol=sha(name),text=sha(code),size=len(code)))
    return info,outputs


def modules(folder):
    out=set()
    for entry in NATIVE:
        paths=list((folder/"ext"/str(entry)).rglob("*.so"))
        assert paths,entry
        for p in paths:
            if not p.name.startswith(("routing_control_","controlled_read_")):
                out.add(p.relative_to(folder))
    return out


def record(clean,root=RESULTS,measured=CACHE):
    paths=modules(clean)
    assert paths==modules(measured)
    assert not (root/RECORD).exists() and not (root/SIZES).exists()
    table=[]
    records=[]
    for path in sorted(paths):
        for arm,base in (("measured",measured),("rebuild",clean)):
            key=dict(id=path.parts[1],path=str(path),arm=arm)
            header,parts=package(base,path)
            records.append(dict(**key,**header,sections=len(parts)))
            for section in parts:
                table.append(dict(**key,**section))
    write_csv(root/RECORD,table)
    write_csv(root/SIZES,records)
    return table,records


def summarize(libs,parts,expected):
    binary=by(libs,("id","path"))
    assert {k[0] for k in binary}==set(map(str,expected))
    cells=by(parts,("id","path","arm"))
    for key,values in binary.items():
        a,b=sorted(values,key=lambda x:x["arm"])
        assert [a["arm"],b["arm"]]==["measured","rebuild"]
        results=[]
        for r in (a,b):
            seq=cells.pop((*key,r["arm"]),[])
            assert len(seq)==int(r["sections"])
            assert all(c["arch"]=="80" and int(c["size"])%16==0 for c in seq)
            assert len({(q["cubin"],q["index"]) for q in seq})==len(seq)
            results.append(seq)
        left,right=results
        fp=lambda u:(u["size"],u["text"])
        common=Counter(map(fp,left))&Counter(map(fp,right))
        count=sum(common.values())
        yield dict(id=key[0],path=key[1],binary_equal=int(a["binary"]==b["binary"]),
                   host_equal=int(a["host"]==b["host"]),gpu=len(left),rebuilt=len(right),
                   shared=count,same_names=int([x["symbol"] for x in left]==[x["symbol"] for x in right]),
                   ordered=int(list(map(fp,left))==list(map(fp,right))),
                   bag=int(count==len(left)==len(right)),bytes=sum(int(x["size"]) for x in left),
                   shared_bytes=sum(int(k[0])*n for k,n in common.items()))
    assert not cells


def stats(root=RESULTS):
    yield from summarize(read(root/SIZES),read(root/RECORD),NATIVE)


def report(root=RESULTS,dest=ROOT):
    table=list(stats(root))
    fields=("binary_equal","host_equal","gpu","rebuilt","shared","same_names","ordered","bag","bytes","shared_bytes")
    for x in table:
        if x["gpu"]!=x["shared"] or x["rebuilt"]!=x["shared"]:
            print(x["path"],x["gpu"],x["rebuilt"],x["shared"])
    counts=dict(tasks=len(NATIVE),libraries=len(table),gpu_libraries=sum(x["gpu"]>0 for x in table),
                **{k:sum(x[k] for x in table) for k in fields})
    print(counts)
    write_csv(dest/"rebuild.csv",table)
    write_csv(dest/"rebuild_counts.csv",[counts])


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("--clean",type=Path)
    p.add_argument("--root",type=Path,default=RESULTS)
    p.add_argument("--dest",type=Path,default=ROOT)
    a=p.parse_args()
    if a.clean:
        record(a.clean,a.root)
    report(a.root,a.dest)
