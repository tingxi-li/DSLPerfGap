"""O. Freeze raw assets and a lossless projection onto CSR repetition counts.

Only the projection hashes and graph summaries belong in the paper bundle.
"""
from argparse import ArgumentParser
import gzip
from hashlib import sha256
from pathlib import Path
import re
import subprocess

from .build import CACHE,HERE
from .design import read
from .stats import write_csv

SOURCE=HERE/"snap_sources.csv"
BASE="https://snap.stanford.edu/data/"
FAMILIES={
    "road":("roadNet-CA","roadNet-PA","roadNet-TX"),
    "web":("web-BerkStan","web-Google","web-NotreDame","web-Stanford"),
    "citation":("cit-HepPh","cit-HepTh","cit-Patents"),
}
NAMES=tuple(x for v in FAMILIES.values() for x in v)
ROOT=CACHE/"snap"
COLS=("n","m","self","zero","max","one","p99","n_ge_32","sum_ge_32")


def digest(v):
    return sha256(v).hexdigest()


def verify():
    rows=read(SOURCE)
    assert len(rows)==10 and tuple(v["name"] for v in rows)==NAMES
    for v in rows:
        name=v["name"]
        assert name in FAMILIES[v["family"]]
        assert v["url"]==BASE+name+".txt.gz"
        for f in ("sha256","counts"):
            assert re.fullmatch(r"[0-9a-f]{64}",v[f])
        n,m,loops,zero,mx,one,p99,long,total=[int(v[k]) for k in COLS]
        assert m>=n>mx>=p99>0 and 0<=one+zero+long<=n and 0<=loops<=n and 32*long<=total<=m
        assert int(v["lines"])>=m
        if v["family"]=="road":
            assert zero==loops==0 and m%2==0 and long==0
    return rows


def collect(family,name):
    import numpy as np
    filename=ROOT/(name+".txt.gz")
    url=BASE+filename.name
    if not filename.exists():
        subprocess.run(["curl","--retry","3","-fsSL",url,"-o",str(filename)+".part"],check=True)
        Path(str(filename)+".part").replace(filename)
    with gzip.open(filename,"rt") as raw:
        header="".join(next(raw) for _ in range(4))
    advertised=re.search(r"Nodes:\s+(\d+)\s+Edges:\s+(\d+)",header)
    assert advertised and "FromNodeId" in header and "ToNodeId" in header
    n,lines=map(int,advertised.groups())
    x=np.loadtxt(filename,dtype=np.int64)
    assert x.shape==(lines,2) and x.min()>=0
    base=int(x.max())+1
    assert base<2**31
    code=np.unique(x[:,0]*base+x[:,1])
    del x
    src,dst=np.divmod(code,base)
    if family=="road":
        assert np.array_equal(code,np.sort(dst*base+src))
    active=np.zeros(base,dtype=bool)
    active[src]=True
    active[dst]=True
    assert n==int(active.sum())
    # adj_t stores destination as row. Include source-only vertices, not ID gaps.
    counts=np.bincount(dst,minlength=base)[active].astype("<i8")
    m=int(counts.sum())
    assert counts.shape==(n,) and m==len(code)
    path=ROOT/(name+".i64")
    counts.tofile(path)
    return dict(name=name,family=family,url=url,sha256=digest(filename.read_bytes()),
                lines=lines,n=n,m=m,self=int((src==dst).sum()),zero=int((counts==0).sum()),
                max=int(counts.max()),one=int((counts==1).sum()),
                p99=int(np.quantile(counts,.99,method="lower")),n_ge_32=int((counts>=32).sum()),
                sum_ge_32=int(counts[counts>=32].sum()),counts=digest(counts.tobytes()))


def main(record):
    ROOT.mkdir(parents=True,exist_ok=True)
    rows=[]
    for family,names in FAMILIES.items():
        for name in names:
            z=collect(family,name)
            print(name,*[z[k] for k in COLS],flush=True)
            rows.append(z)
    if record:
        write_csv(SOURCE,rows)
    assert verify()==[{k:str(v) for k,v in row.items()} for row in rows]


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("--record",action="store_true")
    main(p.parse_args().record)
