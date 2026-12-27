"""Audit the M singleton stride amendment entirely from the two preflights."""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from .audit import source
from .build import HERE
from .lm_check import TOTAL,manifest
from .lm_design import ARMS,grid,sequence
from .lm_frame import OPS
from .stats import data,write_csv

ROOT=HERE/"attempts/lm_stride"
TABLE=ROOT/"cases.csv"


def load(path,p,mods):
    r=data(path/f"{p}-0.jsonl.gz")
    assert r[1]["smoke"] and r[1]["pr"]==p and r[1]["run"]==0
    assert r[1]["builds"]==mods
    assert all(source(name,val) for name,val in r[0]["digest"].items())
    assert not any(t["kind"]=="time" for t in r)
    a={t["index"]:t for t in r if t["kind"]=="case"}
    v={t["index"]:t for t in r if t["kind"]=="check" and t["stage"]=="initial"}
    f={t["index"]:t["valid"] for t in r if t["kind"]=="finish"}
    assert set(a)==set(v)==set(f) and len(a)==len(grid(p))
    for i,q in enumerate(sequence(p,0)):
        x=q["index"]
        assert a[x]["params"]==q and a[x]["position"]==i
        assert v[x]["intact"] and v[x]["valid"]==all(z["valid"] for z in v[x]["results"].values())
    return a,v,f


def compare(after):
    mods=manifest()
    total=0
    for p in OPS:
        a,v,f=load(ROOT/"msm",p,mods[p])
        b,w,g=load(after,p,mods[p])
        for i in sorted(a):
            total+=1
            assert a[i]["draw"]==b[i]["draw"]
            x,y=a[i]["meta"],b[i]["meta"]
            assert x["input"]==y["input"]
            assert x["pointers"]==y["pointers"]
            if p!=4140:
                assert x==y and f[i]
                continue
            assert {k:t for k,t in x.items() if k!="strides"}=={k:t for k,t in y.items() if k!="strides"}
            assert x["strides"][:-1]==y["strides"][:-1]
            q=a[i]["params"]
            n=q["b"]
            pages=x["pages"]//n
            u,z=x["strides"][-1],y["strides"][-1]
            assert z==[pages,1]
            assert u==([1,n] if n==1 or pages==1 else z)
            assert f[i]==(u[0]==pages)
            values={}
            for k in ARMS:
                t,h=v[i]["results"][k],w[i]["results"][k]
                assert t["valid"]==(k=="new" or f[i])
                values["prior_"+k+"_bad"]=t["bad"]
                values["revised_"+k+"_bad"]=h["bad"]
            yield dict(index=i,stage=q["stage"],layout=q["layout"],bits=q["bits"],batch=n,width=pages,
                       prior_row=u[0],prior_col=u[1],row=z[0],col=z[1],prior_valid=int(f[i]),
                       revised_valid=int(g[i]),input=x["input"],**values)
    assert total==TOTAL


def main():
    cli=ArgumentParser()
    cli.add_argument("--after",type=Path,default=ROOT/"after")
    cli.add_argument("--publish",action="store_true")
    args=cli.parse_args()
    pairs=list(compare(args.after))
    assert len(pairs)==125 and sum(not x["prior_valid"] for x in pairs)==62
    with TemporaryDirectory() as tmp:
        out=Path(tmp)/"cases.csv"
        write_csv(out,pairs)
        if args.publish:
            with TABLE.open("xb") as f:
                f.write(out.read_bytes())
        assert out.read_bytes()==TABLE.read_bytes()
    print("Matched",TOTAL,"inputs including",len(pairs),"fill cases")
    print(Counter((q["prior_valid"],q["revised_valid"]) for q in pairs))


if __name__=="__main__":
    main()
