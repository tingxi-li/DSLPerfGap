"""Raw CoaT ledger checks shared by the launcher and offline analysis."""
from collections import Counter
from itertools import product
from math import isfinite

from .build import RESULTS
from .coat_design import (FULL, KERNEL, LAYOUTS, P, REPS, SCOPES, VERSION, assign, entry, images,
                          seed, sites, spec, work)
from .design import read
from .graph_report import by
from .stats import data


def graph(nodes):
    def key(n):
        if n["kind"]:
            return n["kind"],
        assert n["kernel"] and n["status"]==0 and min(n["block"]+n["grid"])>0
        return (0,n["kernel"],tuple(n["grid"]),tuple(n["block"]),n["shared"])
    assert any(not n["kind"] for n in nodes)
    return Counter(key(n) for n in nodes)


def launches(sub,model,b,t):
    targets={}
    for q in sites(model):
        i=q["site"]
        row,=[v for v in sub if v["kind"]=="isolated" and v["phase"]=="bare" and v["site"]==i]
        packed,=[v for v in sub if v["kind"]=="isolated" and v["phase"]=="packed" and v["site"]==i]
        key,=[v for v in sub if v["kind"]=="key" and v["site"]==i]
        assert key["source"]==q["source"] and key["shape"]==[b,8,q["n"],q["d"]]
        assert key["stride"][1:]==[q["d"],24*q["d"],1] and len(key["sha"])==64
        for layout in LAYOUTS:
            cfg=spec(q,b,t,layout)
            assert row["cfg"][layout]==packed["cfg"][layout]==cfg
            for a in KERNEL:
                tag=layout+"-"+a
                nodes=row["nodes"][tag]
                kernels=[z for z in nodes if z["kind"]==0]
                real=graph(nodes)
                targets[i,layout,a]=real
                assert real<=graph(packed["nodes"][tag])
                if a in ("old","aa"):
                    assert all("NormalSoftmaxForward" not in z["kernel"] for z in kernels)
                else:
                    y,=kernels
                    assert "NormalSoftmaxForward" in y["kernel"]
                    assert y["block"]==[4 if a=="x4" else cfg["bx"],cfg["by"],1]
            assert targets[i,layout,"old"]==targets[i,layout,"aa"]
            assert targets[i,layout,"new"]==targets[i,layout,"twin"]
    parts=[v for v in sub if v["kind"]=="graph"]
    assert Counter((x["layout"],x["arm"]) for x in parts)==Counter(product(LAYOUTS,FULL))
    extras={}
    for v in parts:
        expected=Counter()
        for q in sites(model):
            i=q["site"]
            expected.update(targets[i,v["layout"],assign(v["arm"],i)])
        full=graph(v["nodes"])
        assert expected<=full and v["target"]==sum(expected.values())
        assert sum((full-expected).values())==v["non_target"]
        assert extras.setdefault(v["layout"],full-expected)==full-expected


def timings(sub,model,smoke):
    n=1 if smoke else REPS
    actual=Counter()
    for row in sub:
        kind=row["kind"]
        if kind=="time":
            full=row["phase"]=="model"
            names=sorted(x+"-"+y for x,y in product(LAYOUTS,FULL if full else KERNEL))
            size=21 if full else 31
            assert sorted(row["samples"])==names
            assert all(len(s)==size and all(v>0 and isfinite(v) for v in s) for s in row["samples"].values())
            assert len(row["order"])==size and all(sorted(v)==names for v in row["order"])
            assert row["wall_s"]>0 and row["inner"]==1 and row["prep"]==(None if full else "evict")
            actual[row["phase"],row["request" if full else "site"]]+=1
        elif kind=="check":
            assert row["intact"] and row["exact"]
            assert set(row["quality"])=={x+"-"+y for x,y in product(LAYOUTS,KERNEL)}
        elif kind=="logits":
            assert all(set(row[k])==set(FULL) for k in ("quality","outputs","reference","parent"))
            assert all(v["count"]==len(sites(model)) for v in row["quality"].values())
            assert row["outputs"]["old"]==row["outputs"]["aa"]
            assert row["outputs"]["new"]==row["outputs"]["x4"]==row["outputs"]["twin"]
        elif kind=="matched":
            assert row["guard"] and set(row["layouts"])==set(FULL)
        elif kind=="after":
            assert row["exact"] and row["intact"]
    seq=list(range(len(sites(model))))
    expected=Counter(product(SCOPES,seq))+Counter(("model",j) for j in range(n))
    assert actual==(Counter() if smoke else expected)
    assert Counter((t["site"],t["phase"],t["stage"]) for t in sub if t["kind"]=="check")==Counter(
        product(seq,SCOPES,("before","after")))
    assert Counter((t["request"],t["layout"]) for t in sub if t["kind"]=="logits")==Counter(product(range(n),LAYOUTS))
    assert Counter((t["request"],t["kind"]) for t in sub if t["kind"] in ("matched","after"))==Counter(
        product(range(n),("matched","after")))


def load(folder,model,r,root=RESULTS):
    records=data(folder/f"{model}-{r}.jsonl.gz")
    assert records[0]["seed"]==seed(model,r)
    assert all(not t["hw"]["other"] for t in records if "hw" in t)
    config=records[1]
    dry=r==3
    assert config["kind"]=="config" and config["model"]==model and config["run"]==r
    assert config["pr"]==P and config["smoke"]==dry and config["calls"]==sites(model)
    assert config["weights"]==entry(model) and config["ids"]==images(r) and config["timm"]==VERSION
    assert config["builds"]==[v for file in ("framework_builds","fw_dispatch_builds")
                              for v in read(root/(file+".csv")) if int(v["pr"])==P]
    assert records[-2]["kind"]=="complete" and records[-2]["count"]==4
    pieces=by(records[2:-2],("dtype","batch"))
    assert list(pieces)==work(model,r)
    for (t,b),sub in pieces.items():
        assert all((x["model"],x["pr"],x["run"])==(model,P,r) for x in sub)
        assert sub[-1]["kind"]=="end"
        launches(sub,model,b,t)
        timings(sub,model,dry)
    return pieces
