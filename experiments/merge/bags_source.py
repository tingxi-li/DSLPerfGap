"""Trace the ordinary and trailing-index paths to first-parent FBGEMM landings."""
from argparse import ArgumentParser
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import os
import re
import subprocess
import tarfile

from .build import CACHE,HERE
from .design import read
from .stats import write_csv

URL="https://github.com/pytorch/FBGEMM"
TIP="8b7a5bf10ecadcf02372d703b88a72ccc1915ffe"
REPO=Path(os.environ.get("BAG_REPO",CACHE.parent/"fbgemm"))
SOURCE="fbgemm_gpu/codegen/utils/embedding_bounds_check_v2.cu"
HOST="fbgemm_gpu/codegen/utils/embedding_bounds_check_host.cpp"
INC="fbgemm_gpu/include"
PRS=(6835,7021)
REVISIONS={
    6835:("5bed4d4a9e2890be1abb8b318f516ab0d5fe5b4c","8720c77e33b9e329b52a60695c3d1dcff4a1127f",
          "00d27579b5f5cb551456247f7f4df149487646d1"),
    7021:("d3fc349ae200e625e3ac6a1fc05bef33653cec21","a743c7b27cfac6e666fc852d296033716836c386",
          "7abd2ae718e30f8eb81aa5067d7686120cafe97e")}
SOURCES=HERE/"bags_sources.csv"
EXAMPLES=HERE/"bags_examples.csv"


def digest(x):
    return sha256(x if isinstance(x,bytes) else x.encode()).hexdigest()


def git(*args):
    return subprocess.check_output(["git","-C",str(REPO),*args])


def fetch():
    if not REPO.exists():
        REPO.parent.mkdir(parents=True,exist_ok=True)
        subprocess.run(["git","clone","--filter=blob:none","--single-branch","--no-checkout",
                        "--shallow-since=2026-11-01",URL+".git",str(REPO)],check=True)
    origin=git("config","--get","remote.origin.url").decode().strip()
    assert origin.removesuffix(".git")==URL
    git("fetch","--no-tags","--depth=1","--filter=blob:none","origin",
        *(f"+refs/pull/{p}/head:refs/remotes/pull/{p}" for p in (*PRS,7042)))


def blob(ref,name):
    return git("rev-parse",ref+":"+name).decode().strip()


def sources():
    history=git("rev-list","--first-parent",TIP).decode().splitlines()
    for p,(parent,landing,head) in REVISIONS.items():
        assert history[history.index(landing)+1]==parent
        assert git("show","-s","--format=%P",landing).decode().strip()==parent
        title=git("show","-s","--format=%s",landing).decode().strip()
        assert title.endswith(f"(#{p})")
        assert git("rev-parse",f"pull/{p}").decode().strip()==head
        assert blob(landing,SOURCE)==blob(head,SOURCE) and blob(parent,SOURCE)!=blob(head,SOURCE)
        assert blob(landing,HOST)==blob(parent,HOST)==blob(head,HOST)
        changed=git("diff","--name-only",head,landing,"--",INC).decode().splitlines()
        assert changed==([] if p==6835 else [INC+"/fbgemm_gpu/embedding_forward_template_helpers.cuh"])
        for side,ref in zip(("old","new","pr"),(parent,landing,head)):
            yield dict(pr=p,url=f"{URL}/pull/{p}",side=side,revision=ref,tip=TIP,parent=parent,
                       first_parent=landing,source=blob(ref,SOURCE),headers=blob(ref,INC),host=blob(ref,HOST),
                       sha256=digest(git("show",ref+":"+SOURCE)),header_differences=len(changed),
                       body=digest(git("show","-s","--format=%B",landing)))


def extract(p,msg):
    """Two non-VBE example tables, excluding sweeps and VBE variants."""
    def row(i,line,b,t,length,old,new):
        return dict(pr=p,mode="WARNING" if p==6835 else "WARNING_ALLOW_TRAILING_INDICES",
                    batch=b,tables=t,length=length,entries=40000000 if p==6835 and b==15492998 else 100000,
                    card="H100",gate_off_us=old,gate_on_us=new,line=i,sha256=digest(line))
    for i,line in enumerate(msg.splitlines(),1):
        if p==6835:
            if line.startswith("| T=1, B=15.5M, L=1 (TBE fwd trace)"):
                b,t,length=15492998,1,1
            else:
                match=re.match(r"^\| B=(\d+), T=(\d+), L=(\d+) \|",line)
                if not match:
                    continue
                b,t,length=map(int,match.groups())
            parts=[x.strip() for x in line.split("|")]
            assert len(parts)==8 and all(float(x)>0 for x in parts[3:5])
            yield row(i,line,b,t,length,*parts[3:5])
        elif re.match(r"^\| (2048|131072|15492998) \| (1|32) \|",line):
            parts=[x.strip() for x in line.split("|")]
            assert len(parts)==7
            b,t=map(int,parts[1:3])
            for length,values in zip((1,20,100),parts[3:6],strict=True):
                if values:
                    a,_,c,*_=values.split()
                    assert float(a)>0 and float(c)>0
                    yield row(i,line,b,t,length,a,c)


def examples():
    for p,(_,landing,_) in REVISIONS.items():
        table=list(extract(p,git("show","-s","--format=%B",landing).decode()))
        assert len(table)==(10 if p==6835 else 11)
        yield from table


def original(ref,folder):
    """Read each original include tree under its verified Git object ID."""
    path=folder/INC
    path.mkdir(exist_ok=True,parents=True)
    with tarfile.open(fileobj=BytesIO(git("archive",ref,INC)),mode="r:") as tar:
        for member in tar:
            if member.isdir():
                continue
            f=folder/member.name
            assert member.isfile() and f.resolve().is_relative_to(path.resolve())
            f.parent.mkdir(exist_ok=True,parents=True)
            f.write_bytes(tar.extractfile(member).read())
    return git("show",ref+":"+SOURCE).decode()


def verify(save=False):
    for path,seq in ((SOURCES,list(sources())),(EXAMPLES,list(examples()))):
        if save:
            assert not path.exists()
            write_csv(path,seq)
        assert read(path)==[{k:str(v) for k,v in t.items()} for t in seq]
        print(path.name,len(seq))


if __name__=="__main__":
    parser=ArgumentParser()
    parser.add_argument("--fetch",action="store_true")
    parser.add_argument("--save",action="store_true")
    args=parser.parse_args()
    if args.fetch:
        fetch()
    verify(args.save)
