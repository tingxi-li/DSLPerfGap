"""Fixed-toolchain control for differing generated ORT and ATen units."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from .build import HERE
from .clean_code import package
from .design import read
from .graph_report import ROOT
from .later_lineage import PIN,BINDINGS,ROLES,compare,git,manifests,public_unit,sha
from .stats import write_csv

OBJECTS=HERE/"later_lineage_objects.csv"
SECTIONS=HERE/"later_lineage_sections.csv"
TARGETS={"7592","13641","151917"}
MIRROR={"old":"ancestor","new":"head"}


def rebuild(clones,t,r,ref,dest,add_padding=False):
    from . import ort_build,lanes_build,lanes_extract
    mod=ort_build if r["frame"]=="J" else lanes_build
    assert mod.TARGET==ref["arch"]=="80" and sha("\n".join(mod.FLAGS))==ref["command"]
    repo={"J":"onnxruntime","L":"pytorch"}[r["frame"]]
    raw={k:git(clones/repo,"cat-file","blob",h) for k,h in json.loads(r["files"]).items()}
    p=int(t["pr"])
    code,header=public_unit(t["frame"],p,ROLES[t["role"]],raw)
    assert sha(code)==t["source"] and header==t["headers"]
    if add_padding:
        assert p==151917 and t["role"] in MIRROR.values()
        code=pad_lines(code)
    dest.mkdir(parents=True)
    inc={}
    flags=list(mod.FLAGS)
    if mod is lanes_build:
        import torch
        assert torch.version.git_version==mod.TIP and torch._C._GLIBCXX_USE_CXX11_ABI
        flags=[s.format(torch=Path(torch.__file__).resolve().parent) for s in flags]
        inc=lanes_extract.headers(p,{Path(k).name:v for k,v in raw.items()})
    for f,text in dict(inc,**{"operator.cu":code,"export.map":mod.EXPORT}).items():
        out=dest/f
        out.parent.mkdir(parents=True,exist_ok=True)
        out.write_text(text)
    subprocess.run(["nvcc",*flags],cwd=dest,check=True,stdout=subprocess.DEVNULL)


def collect(clones,folder):
    from . import lanes_build,ort_build
    assert not any((folder/f.name).exists() for f in (OBJECTS,SECTIONS))
    assert {t["pr"] for t in compare() if t["frame"] in "JKL" and not t["generated"]}==TARGETS
    rec=manifests()
    inv={(r["pr"],r["role"]):r for r in read(PIN)}
    bind={(t["pr"],t["role"]):t for t in read(BINDINGS)}
    objects=[]
    parts=[]
    for p in sorted(TARGETS,key=int):
        for side in MIRROR:
            f=inv[p,side]["frame"]
            ref=rec[f,p,side]
            print(f,p,side,flush=True)
            for arm in ("measured","rebuild","review"):
                role=MIRROR[side] if arm=="review" else side
                u=bind[p,role]
                with TemporaryDirectory() as tmp:
                    if arm=="measured":
                        binary=(lanes_build.binary if f=="L" else ort_build.library)(int(p),side)
                        path=binary.parent
                    else:
                        path=Path(tmp)/"check"
                        rebuild(clones,u,inv[p,role],ref,path)
                    meta,sections=package(path,"operator.so")
                    assert sections and meta["binary"]==sha256((path/"operator.so").read_bytes()).hexdigest()
                    if arm=="measured":
                        assert meta["binary"]==ref["compiled"]
                    key=dict(pr=p,frame=f,side=side,arm=arm)
                    objects.append(dict(**key,role=role,revision=u["revision"],source=u["source"],
                                        command=ref["command"],**meta,sections=len(sections)))
                    parts.extend(dict(**key,**s) for s in sections)
    for path,rows in ((OBJECTS,objects),(SECTIONS,parts)):
        write_csv(folder/path.name,rows)
        print(path.name,len(rows))



def pad_lines(text):
    # The measured source has three conditional/other-platform lines
    # above the shared call and one #endif below. Do not touch any token.
    statement="    fastAtomicAdd(self_data_start, index, numel, *src_data, true);\n"
    assert text.count(statement)==2 and "__gfx940__" not in text
    assert text.splitlines(keepends=True)[38]==statement
    return text.replace(statement,"\n\n\n"+statement+"\n",1)


def padded(clones,folder):
    name=folder/"later_lineage_padding.csv"
    assert not name.exists()
    actual=read(folder/SECTIONS.name)
    obj=read(folder/OBJECTS.name)
    inv={(r["pr"],r["role"]):r for r in read(PIN)}
    bind={(t["pr"],t["role"]):t for t in read(BINDINGS)}
    output=[]
    p="151917"
    refs=manifests()
    for side,role in MIRROR.items():
        print("blank lines",side,flush=True)
        with TemporaryDirectory() as tmp:
            dest=Path(tmp)/"check"
            rebuild(clones,bind[p,role],inv[p,role],refs["L",p,side],dest,add_padding=True)
            digest=sha((dest/"operator.cu").read_text())
            h,sec=package(dest,"operator.so")
            assert sec
            keep=lambda t:t["pr"]==p and t["side"]==side and t["arm"]=="measured"
            measured,=filter(keep,obj)
            assert int(measured["sections"])==len(sec)
            for x,y in zip(sec,filter(keep,actual),strict=True):
                assert all(str(x[k])==y[k] for k in ("cubin","index","arch","symbol","size"))
                output.append(dict(pr=p,side=side,role=role,original=bind[p,role]["source"],padded=digest,
                                   host=h["host"],library=h["binary"],**x))
    write_csv(name,output)
    print(len(output),"padded sections")


def verify_objects(root=HERE):
    from .fw_lineage import verify_objects as verify_code
    archived=manifests()
    sources={(t["pr"],t["role"]):t for t in read(root/BINDINGS.name)}
    assert {t["pr"] for t in compare(root/PIN.name,root/BINDINGS.name)
            if t["frame"] in "JKL" and not t["generated"]}==TARGETS
    objs=read(root/OBJECTS.name)
    tables={(int(q["pr"]),q["side"],q["arm"]):q for q in objs}
    assert len(tables)==len(objs)==18
    parts={}
    for q in read(root/SECTIONS.name):
        tag=int(q["pr"]),q["side"],q["arm"]
        assert q["frame"]==tables[tag]["frame"]
        parts.setdefault(tag,[]).append(q)
    out=[]
    for p in sorted(TARGETS,key=int):
        for side,mirror in MIRROR.items():
            actual=sources[p,side]
            f=actual["frame"]
            ref=archived[f,p,side]
            for arm in ("measured","rebuild","review"):
                q=tables[int(p),side,arm]
                assert q["frame"]==f and q["command"]==ref["command"]
                assert q["role"]==(mirror if arm=="review" else side)
            original=dict(**actual,library=ref["compiled"],arch=ref["arch"])
            out.append(verify_code((int(p),side),tables,parts,original,sources[p,mirror]))
    assert not tables and not parts
    return out


def verify_pad(root=HERE):
    bindings={(t["pr"],t["role"]):t for t in read(root/BINDINGS.name)}
    objs=read(root/OBJECTS.name)
    sections=read(root/SECTIONS.name)
    padding=read(root/"later_lineage_padding.csv")
    assert len(padding)==11
    result=[]
    for side,role in MIRROR.items():
        def items(rows,arm=None):
            return [x for x in rows if x["pr"]=="151917" and x["side"]==side and
                    (arm is None or x["arm"]==arm)]
        base,=items(objs,"measured")
        branch,=items(objs,"review")
        control=items(padding)
        assert len(control)==int(base["sections"])
        hashes="original","padded","host","library"
        assert len({tuple(x[f] for f in hashes) for x in control})==1
        first=control[0]
        assert first["original"]==branch["source"]==bindings["151917",role]["source"]
        assert first["padded"] not in (branch["source"],base["source"])
        equal=0
        for ref,alt,z in zip(items(sections,"measured"),items(sections,"review"),control,strict=True):
            assert z["role"]==role and all(len(z[f])==64 for f in (*hashes,"text"))
            assert all(ref[f]==alt[f]==z[f] for f in ("arch","symbol","index","cubin","size"))
            assert ref["text"]!=alt["text"]
            equal+=z["text"]==ref["text"]
        result.append(dict(pr=151917,side=side,padding_lines=4,sections=len(control),restored=equal,
                           same_host=int(first["host"]==base["host"])))
    return result


def main(dest=ROOT):
    out=verify_objects()
    write_csv(dest/"later_lineage_compiled.csv",out)
    write_csv(dest/"later_lineage_lines.csv",verify_pad())
    print(len(out),"sides",sum(t["measured_n"] for t in out),"device sections")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collect",type=Path,help="output directory for new object records")
    parser.add_argument("--clones",type=Path)
    args=parser.parse_args()
    if args.collect:
        if args.clones is None:
            parser.error("--collect requires --clones")
        collect(args.clones,args.collect)
        padded(args.clones,args.collect)
    else:
        main()
