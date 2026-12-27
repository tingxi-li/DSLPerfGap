"""Build deployment ranking inputs from recorded shapes and call counts alone."""
from collections import Counter
import json
from math import prod

from .build import RESULTS
from .design import read
from .fidelity import join
from .graph_report import ROOT, by
from .later_contexts import menu
from .model_sensitivity import PRIMARY
from .stats import data


def record(panel, key, study, model, pr, sites, shape, quantity):
    assert isinstance(sites,int) and sites>=0
    assert shape and all(isinstance(t,int) and t>0 for t in shape)
    return dict(panel=panel,key=key,study=study,model=model,pr=int(pr),sites=sites,
                quantity=quantity,shape="x".join(map(str,shape)),volume=prod(shape),
                exposure=sites*prod(shape))


def earlier(root):
    for study in PRIMARY:
        if study=="attention_scope":
            continue
        for f in sorted((root/study).glob("*-0.jsonl.gz")):
            if f.name.startswith("mixed-"):
                continue
            for t in data(f):
                if t["kind"]!=("model_meta" if study=="air_model" else "trace") or int(t["pr"])==4733:
                    continue
                assert t["run"]==0
                options=[t]
                n=1
                if study=="air_model":
                    metric, shape = "probabilities",[t["batch"],t["vocab"]]
                    options=[dict(t,p=prob) for prob in (.5,.8,1.)]
                elif study=="lookup":
                    metric, shape = "lookup output",[t["length"],t["shape"][1]]
                elif study=="kv_history":
                    metric, shape = "logical scores",[t["heads"],t["chunk"],t["length"]]
                    n=t["layers"]
                elif study=="lm_scope":
                    metric, shape = "activation",t["shape"]
                    n=len(t["sites"])
                else:
                    assert study in ("sites","awq")
                    sig=t["signatures"][0]
                    assert sig["index"]==0 and sig["sites"][0]==t["order"][0]
                    metric, shape = "activation",sig["shape"]
                    n=t["n"]
                    if study=="awq":
                        n=t["dequant"]
                        metric="dequantized weights"
                        shape=[shape[0],shape[1]*8]
                    assert prod(shape)==sig["size"]
                for item in options:
                    key="/".join(join(study,item,PRIMARY[study]))
                    yield record("first",key,study,t["model"],t["pr"],n,shape,metric)


def geometry(path, headings, **filters):
    columns=(*headings,"shape")
    return [{k:t[k] for k in columns} for t in read(path)
            if all(t[k]==str(v) for k,v in filters.items())]


def subsequent(root,dest):
    header=("model","index")
    guard=by(geometry(dest/"guard_slots.csv",header,run=0,slot=0),header)
    header=("model","batch","layout","dtype")
    flat=by(geometry(dest/"flat_signatures.csv",header,run=0,slot=0),header)
    header=("entry","batch","size")
    tile=by([{**{k:t[k] for k in header},"out":t["out"]} for t in read(dest/"zoo_sites.csv")
             if t["run"]=="0" and t["site"]=="0"],header)
    cases={}
    for c in menu():
        if c.study=="guard":
            t,=guard[c.key,str(c.index)]
            metric,shape="activation",json.loads(t["shape"])
        elif c.study=="flat":
            t,=flat[c.key,str(c.batch),c.placement,c.dtype]
            metric,shape="activation",json.loads(t["shape"])
        elif c.study=="zoo_replay":
            v,=tile[c.key,str(c.batch),str(c.size)]
            metric,shape="Tile output",json.loads(v["out"])
        else:
            if (c.study,c.key) not in cases:
                cases[c.study,c.key]={t["index"]:t.get("params",t.get("q"))
                                      for t in data(root/c.study/f"{c.key}-0.jsonl.gz")
                                      if t["kind"]=="case"}
            q=cases[c.study,c.key][c.index]
            if c.study=="gat":
                metric,shape="CSR rows",[q["n"]]
            else:
                assert c.study in ("score_fp","score_path","backend")
                assert q["layers"]==c.sites and (q["n"],q["q"])==tuple(map(int,c.geometry.split("/")))
                metric,shape="logical scores",[q["heads"],q["q"],q["n"]]
        yield record("later",c.case,c.study,c.model,c.pr,c.sites*c.active,shape,metric)


def catalog(root=RESULTS,dest=ROOT):
    rows=[*earlier(root),*subsequent(root,dest)]
    assert Counter(t["panel"] for t in rows)==dict(first=227,later=314)
    assert len({t["key"] for t in rows})==len(rows)
    return sorted(rows,key=lambda t:(t["panel"],t["pr"],t["key"]))


if __name__=="__main__":
    entries=catalog()
    print("Total",len(entries),"active",sum(t["sites"]>0 for t in entries))
