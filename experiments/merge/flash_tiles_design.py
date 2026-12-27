"""Controls for the width, warps and pipeline changes in LMDeploy #3465."""
from argparse import ArgumentParser
from random import Random

from .build import HERE
from .design import read
from .lm_design import cdiv,flash
from .stats import write_csv

PR=3465
GRID=HERE/"flash_tiles_grid.csv"
GEOMETRY={"source":(8,2,128),"q3":(16,8,128),"qwen":(14,2,64)}
FOCUS=(1,2,31,32,33,62,63,64,65,66,96,126,127,128,129,130,191,192,193,255,256,257,512,1024,2048,4096)
EDGE=(1,63,64,65,127,128,129,192,193,256,512,4096)
STEPS=((63,64),(64,65),(65,66),(127,128),(128,129),(129,130),
       (191,192),(192,193),(255,256),(256,257))
ARM={"old":(64,4,4),"aa":(64,4,4),"pipe":(64,4,3),"warp":(64,8,4),
     "narrow":(64,8,3),"wide":(128,4,3),"new":(128,8,3)}
# Letters in a contrast always refer to the endpoints, numerator last.
COMPARE=(("old","aa"),("old","new"),("old","pipe"),("old","warp"),
         ("pipe","narrow"),("warp","narrow"),("pipe","wide"),
         ("wide","new"),("narrow","new"),("old","narrow"))
BLOCKS=31
PHASES={"single":1,"series":8}
PAD=64


def seed(r):
    return 7864181+r*37541447


def count(q,past,causal,bn):
    """Static source-level trip counts, per head. M=128 in every arm."""
    pure=tail=0
    for offset in range(0,q,128):
        nt=q+past
        stop=(past+offset if causal else nt)//bn*bn
        end=min(nt,stop+128+bn) if causal else nt
        pure+=stop//bn
        tail+=cdiv(end-stop,bn)
    return pure,tail


def width(n,mode):
    if mode=="dense":
        return n
    if mode=="aligned":
        return (cdiv(n,PAD)+1)*PAD
    assert mode=="fixed"
    return 8448


def coords():
    for family in GEOMETRY:
        for q in FOCUS:
            yield family,"causal",q,0,1,"aligned"
        for q in EDGE:
            yield family,"full",q,0,0,"aligned"
        for q in (2,64,128):
            for past in (63,64,65,127,128,129,1024,8192):
                yield family,"chunk",q,past,1,"aligned"
    for mode in ("fixed","dense"):
        for q in FOCUS:
            yield "source","stride",q,0,1,mode


def build():
    for i,(family,stage,q,past,causal,mode) in enumerate(coords()):
        h,k,d=GEOMETRY[family]
        x=flash(q,d,h,k,causal=causal,past=past)
        capacity=width(q+past,mode)
        old0,old1=count(q,past,causal,64)
        new0,new1=count(q,past,causal,128)
        yield dict(index=i,op="prefill",pr=PR,family=family,stage=stage,q=q,past=past,
                   total=q+past,causal=causal,mode=mode,capacity=capacity,h=h,kv=k,d=d,params=x.params(),
                   ctas=h*cdiv(q,128),old_pure=old0,old_masked=old1,new_pure=new0,new_masked=new1)


def verify():
    panel=list(build())
    assert len(panel)==len({(t["params"],t["mode"]) for t in panel})==238
    for v,u in zip(panel,read(GRID),strict=True):
        assert all(str(v[j])==u[j] for j in v)
    return panel


def sequence(r):
    panel=verify()
    Random(seed(r)).shuffle(panel)
    return panel


if __name__=="__main__":
    cmd=ArgumentParser()
    cmd.add_argument("--record",action="store_true")
    if cmd.parse_args().record:
        write_csv(GRID,list(build()))
    print("Interactions",len(verify()))
