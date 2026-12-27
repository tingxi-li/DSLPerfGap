"""Workloads and controlled host launch edits on two Paddle indexing paths."""
from dataclasses import replace
from itertools import product
from random import Random
from .build import HERE
from .design import read
from .framework_build import edit
from .framework_design import grid,vector
from .stats import write_csv

PRS=(72225,72623)
ARMS=("old","aa","new","twin","grid","plan","scalar","previous","both","unit")
COLD=ARMS
EIGHT=ARMS[:6]
SCHEDULES={"cold":(COLD,1,"evict"),"eight":(EIGHT,8,"repeat")}
WIDTHS=(1,3,4,7,8,9,10,15,16,17,31,32,33,64,127,128,129,1024)
COUNTS=(64,512,2048,4096,16384)
GRID=HERE/"geometry_grid.csv"


def change(pr,side,unit):
    """Do not edit the kernel. Override the host decisions after natural alignment checks."""
    assert pr in PRS and side=="new"
    text=unit.launch
    n="out_size" if pr==72225 else "remain_numel * slice_size"
    assert all(s not in text for s in ("q.mode","q.flags","q.groups"))
    original="  constexpr int loop_count = 4;"
    marker="      ctx, "+n+", vec_size * loop_count);"
    first=r"""
  // Modes 3..6 implement the scalar, previous grid, both and unit arms.
  fw_require(q.flags>=0 && q.flags<=6);
  if (q.flags==6) vec_size=1;
  const int loop_count = (q.flags==2 || q.flags==6) ? 1 : 4;
"""
    second=r"""
  if (q.flags==1) {
    const int64_t items=NUMEL;
    const int64_t step=static_cast<int64_t>(config.thread_per_block.x)*vec_size;
    config.block_per_grid.x=(items+step-1)/step;
  } else if (q.flags==4 || q.flags==5) {
    fw_require(q.groups>0 && q.mode>0 && q.mode<=1024);
    config.block_per_grid.x=q.groups;
    config.thread_per_block.x=q.mode;
  }
  if (q.flags==3 || q.flags==5) vec_size=1;
""".replace("NUMEL",n)
    changed=edit(edit(text,original,first),marker,marker+second)
    return replace(unit,launch=changed)


def panel():
    keys=list(product(("f16","f32"),WIDTHS,COUNTS,("iid",)))
    keys+=list(product(("f16","f32"),(7,8,31,32,128),(4096,),("same","hot16","cycle")))
    # Keep output count exactly 32,768 over an eleven-point width sweep.
    for t,e in product(("f16","f32"),range(11)):
        c=(t,1<<e,32768>>e,"iid")
        if c not in keys:
            keys.append(c)
    return keys


def features(pr,c,kind,index,source):
    attrs=("m","n","t","inner","k","mode","groups","flags","dist")
    size=(c["m"] if pr==72225 else 1)*c["k"]*c["inner"]
    return dict(pr=pr,op="gather" if pr==72225 else "gather_nd",index=index,
                panel=kind,src=source,origin=c.get("index",""),public=c.get("public",0),
                dev=c.get("dev",0),core=c.get("core",0),**{k:c[k] for k in attrs},size=size,
                vec=vector(c["inner"]),fixed=int(kind=="common" and size==32768 and c["dist"]=="iid"))


def cases(pr):
    history=grid(pr)
    seq=[features(pr,c,"earlier",c["index"],c["source_id"]+pr*100) for c in history]
    for j,(t,w,k,d) in enumerate(panel()):
        m,n=(1,8192) if pr==72225 else (8,1024)
        for mode in ((0,1) if pr==72225 else (0,)):
            c=dict(m=m,n=n,t=t,inner=w,k=k,mode=mode,groups=1,flags=0,dist=d)
            # Full source is identical for a given width and process.
            seq.append(features(pr,c,"common",len(seq),w))
    return seq


def verify(write=False):
    keys=panel()
    assert len(keys)==len(set(keys))
    samples=[c for pr in PRS for c in cases(pr)]
    assert all(t["size"]<2**31 and t["size"]%t["vec"]==0 for t in samples)
    assert len([t for t in samples if t["fixed"]])==3*2*11
    assert len([t for t in samples if t["panel"]=="earlier"])==48
    if write:
        write_csv(GRID,samples)
    assert read(GRID)==[{k:str(v) for k,v in row.items()} for row in samples]
    return samples


def seed(pr,r):
    return 16402139+int(r)*3419077+PRS.index(pr)*431201


def value_seed(c,r):
    return 10**9*(r+16)+c["src"]


def order(pr,r):
    x=cases(pr)
    Random(seed(pr,r)).shuffle(x)
    return x


if __name__=="__main__":
    from argparse import ArgumentParser
    p=ArgumentParser()
    p.add_argument("--write",action="store_true")
    sample=verify(p.parse_args().write)
    print("matched tuples",len(panel()),"total",len(sample))
