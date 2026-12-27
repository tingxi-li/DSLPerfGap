"""Integrity checks shared by the untimed dry run and the timed replication."""
from collections import Counter
from argparse import ArgumentParser
from pathlib import Path
import json

from .build import RESULTS
from .design import read
from .ort_build import MANIFEST
from .ort_design import arms,verify,seed,sequence,state,OPS
from .ort_frame import revisions
from .stats import data


def check_manifest(root=RESULTS):
    rows=read(root/MANIFEST)
    assert len(rows)==40
    assert {(int(x["pr"]),x["side"]) for x in rows}=={(p,v) for p in OPS for v in ("old","new")}
    assert len({(x["arch"],x["command"]) for x in rows})==1
    manifest=revisions()
    for x in rows:
        r=manifest[int(x["pr"])]
        assert r["op"]==x["op"] and r[x["side"]]==x["revision"]
        assert r[x["side"]+"_sha256"]==x["sha256"] and x["sha256"] in json.loads(x["inputs"]).values()
    return rows


def validate(x,meta):
    idx=lambda arm: sorted(json.dumps(node,sort_keys=True) for node in meta[arm])
    assert set(meta)==set(arms(x)) and idx("old")==idx("aa")
    for arm,nodes in meta.items():
        new=arm not in ("old","aa")
        kernels=[q for q in nodes if q["kind"]==0]
        assert all(q["status"]==0 and q["kernel"] and min(q["grid"]+q["block"])>0 for q in kernels)
        op=x["op"]
        n=int(op=="resize" and new)+1
        assert len(kernels)==n,(x,arm,nodes)
        kinds=Counter(q["kind"] for q in nodes)
        required={0:n}
        if op=="onehot" and new and x["opt"][2]==0:
            required[2]=1
        if op=="scatter_elements":
            required[1]=1
        assert dict(kinds)==required,(x,arm,nodes)
        kernel=kernels[0]["kernel"]
        if op=="split":
            assert ("SameSplitDim" in kernel)==(arm=="new" and x["control"]=="generic")
        if op=="pad":
            assert ("PadNCHW" in kernel)==(arm=="new" and x["control"]=="generic")
        if x["pr"]==10891 and x["control"]=="tile16":
            assert "Transpose3D" in kernel
            assert kernels[0]["block"][0]==(32 if arm=="new" else 16)


def preflight(path):
    total=verify()[0]
    lines=data(path)
    assert lines[0]["seed"]==seed(0)
    assert lines[1]["smoke"] and lines[1]["builds"]==check_manifest()
    assert lines[-2]["count"]==total and not lines[-2]["failures"]
    assert not any(x["kind"]=="time" or not x.get("valid",True) for x in lines)
    assert len(lines)==total*5+4
    for i,x in enumerate(sequence(0)):
        pre,c1,c2,meta,end=lines[2+5*i:7+5*i]
        assert pre["params"]==state(x)
        assert c1["stage"]=="initial" and c2["stage"]=="captured"
        validate(x,meta["nodes"])
        assert end["kind"]=="finish"
    print("Verified untimed preflight",total)


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("file",type=Path)
    preflight(p.parse_args().file)
