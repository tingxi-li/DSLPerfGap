"""Public directed index lists. No model or pickle loading."""
from argparse import ArgumentParser
from functools import lru_cache
import gzip
import subprocess

import numpy as np

from .bags_source import digest
from .build import CACHE,HERE
from .design import read
from .stats import write_csv

GRAPH=CACHE/"graphs-bags"
INFO=HERE/"bags_graphs.csv"
ORIENTATIONS=("out","in")
ORDERS=("id","permuted","sorted")
URL="https://snap.stanford.edu/data/"
FIXED={
    "amazon0302":(262111,1234877,"5f1071ac04203b1bc8fc4af5fb473818a180ff1b97e3d7bd716d789801d1f2a3"),
    "cit-HepTh":(27770,352807,"7df944b502bd7b687b0e7e94ba9b0a87f202693254558ae5f8ea45657697eb32"),
    "web-NotreDame":(325729,1497134,"d4f4916db2b45060d4dde21fca2d6d757f245f4397528f72230eff3bb57e499e"),
}


def download():
    GRAPH.mkdir(exist_ok=True,parents=True)
    for k,(_,_,h) in FIXED.items():
        path=GRAPH/(k+".txt.gz")
        if not path.is_file():
            tmp=path.with_suffix(".part")
            subprocess.run(["curl","-fsSL","--retry","3","-o",str(tmp),URL+path.name],check=True)
            assert digest(tmp.read_bytes())==h
            tmp.replace(path)


@lru_cache(maxsize=3)
def edges(k):
    n,m,h=FIXED[k]
    data=(GRAPH/(k+".txt.gz")).read_bytes()
    assert digest(data)==h
    txt=gzip.decompress(data).decode("ascii")
    body="\n".join(row for row in txt.splitlines() if not row.startswith("#"))
    indices=np.fromstring(body,dtype=np.int64,sep=" ")
    assert indices.size==2*m and indices.min()>=0
    names,renumbered=np.unique(indices,return_inverse=True)
    assert len(names)==n and np.array_equal(names[renumbered],indices)
    return renumbered.reshape(m,2)


@lru_cache(maxsize=3)
def original(k,orientation):
    n,m,_=FIXED[k]
    src,dst=edges(k).T
    if orientation=="in":
        src,dst=dst,src
    assert orientation in ORIENTATIONS
    counts=np.bincount(src,minlength=n)
    assert len(counts)==n and counts.sum()==m
    return counts,dst[np.argsort(src,kind="stable")]


def describe(counts):
    n=len(counts)
    tiles=np.pad(counts,(0,(-n)%32)).reshape(-1,32)
    return dict(bags=n,used=int(counts.sum()),lengths=digest(counts.astype("<i8").tobytes()),
                histogram=digest(np.bincount(counts).astype("<i8").tobytes()),
                empty=int((counts==0).sum()),peak=int(max(counts)),
                maxima=int(tiles.max(axis=1).sum()),active=int((tiles.max(axis=1)>0).sum()))


def arrays(k,orientation,order,r):
    lengths,neighbors=original(k,orientation)
    n,m,h=FIXED[k]
    perm=np.arange(n,dtype=np.int64)
    if order=="permuted":
        np.random.RandomState(331709+1021*r).shuffle(perm)
    elif order=="sorted":
        perm=np.argsort(lengths,kind="stable")
    else:
        assert order=="id"
    offsets=np.concatenate(([0],np.cumsum(lengths)))
    sizes=lengths[perm]
    # A stable permutation of whole rows. Keep within-row order.
    new=np.concatenate(([0],np.cumsum(sizes)))
    indices=np.arange(m,dtype=np.int64)+np.repeat(offsets[perm]-new[:-1],sizes)
    flat=neighbors[indices]
    assert np.array_equal(neighbors[indices],flat) and len(perm)==n
    details=dict(graph=k,orientation=orientation,order=order,run=r,source=URL+k+".txt.gz",sha256=h,
                 flat=digest(flat.astype("<i8").tobytes()),permutation=digest(perm.astype("<i8").tobytes()),
                 **describe(sizes))
    return sizes,flat,perm,details


def grid():
    for k in FIXED:
        for d in ORIENTATIONS:
            for r in range(4):
                a,b=original(k,d)
                for order in ORDERS:
                    counts,flat,perm,t=arrays(k,d,order,r)
                    rev=np.argsort(perm)
                    assert np.array_equal(counts[rev],a)
                    before=np.concatenate(([0],np.cumsum(counts)))
                    after=np.concatenate(([0],np.cumsum(a)))
                    restored=flat[np.arange(len(b))+np.repeat(before[rev]-after[:-1],a)]
                    assert np.array_equal(restored,b)
                    yield t


def verify(save=False):
    values=list(grid())
    assert len(values)==72
    if save:
        assert not INFO.exists()
        write_csv(INFO,values)
    assert read(INFO)==[{k:str(v) for k,v in row.items()} for row in values]
    print("Checked index lists",len(values))


if __name__=="__main__":
    parser=ArgumentParser()
    parser.add_argument("--fetch",action="store_true")
    parser.add_argument("--save",action="store_true")
    options=parser.parse_args()
    if options.fetch:
        download()
    verify(options.save)
