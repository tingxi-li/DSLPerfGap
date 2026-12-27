"""Rebuild the existing unlocked index-frequency control. See LOCALITY.md."""
from collections import Counter
from hashlib import sha256
from experiments.pilot import model_report as historic
from experiments.pilot import report as old
from .graph_report import ROOT,by
from .stats import data,write_csv

ARMS={"aa","inc","tile","row1","row8","liger"}
DIST={"balanced","permuted","remap","real","random","zero"}


def verify(records):
    assert all(sha256((old.RESULTS.parent/f).read_bytes()).hexdigest()==h
               for f,h in records[0]["digest"].items())
    checks=[x for x in records if x["kind"]=="check"]
    times=[x for x in records if x["kind"]=="time"]
    assert len(checks)==216 and len(times)==648
    keys=("model","tokens","request")
    index=by(checks,keys)
    tick=by(times,keys)
    assert set(index)==set(tick)
    doc={}
    for key,group in index.items():
        rows={x["distribution"]:x for x in group}
        assert len(group)==6 and set(rows)==DIST
        assert all(set(x["exact"])==ARMS for x in group)
        assert Counter((x["distribution"],x["phase"]) for x in tick[key])==Counter(
            (d,p) for d in DIST for p in ("evict","repeat","hot8"))
        for x in tick[key]:
            n=13 if x["phase"]=="hot8" else 19
            assert x["inner"]==(8 if n==13 else 1)
            assert len(x["order"])==n
            assert all(set(a)==ARMS and len(a)==6 for a in x["order"])
            assert set(x["samples"])==ARMS and all(len(o)==n and min(o)>0 for o in x["samples"].values())
        r=rows["real"]
        assert all(x["ids"]==r["ids"] for x in group)
        assert rows["zero"]["unique"]==1
        assert rows["zero"]["max_freq"]==r["tokens"]
        assert all(rows[a]["unique"]==r["unique"] for a in ("permuted","balanced","remap"))
        for a in ("permuted","remap"):
            assert all(r[k]==rows[a][k] for k in ("max_freq","min_freq"))
        assert rows["balanced"]["max_freq"]-rows["balanced"]["min_freq"]<=1
        assert r["batch"]==len(r["ids"]) and r["batch"]*r["length"]==r["tokens"]
        doc[key]=r["ids"]
    refs={}
    for model in ("qwen","tiny"):
        blocks=[]
        for j in range(6):
            sets=sorted([d for (m,n,q),d in doc.items() if m==model and q==j],key=len)
            assert len(sets)==3 and sets[0]==sets[1]==sets[-1][:1] and len(sets[-1])==4
            blocks.extend(sets[-1])
        assert len(set(blocks))==24
        refs[model]=blocks
    return refs


def report(dest=ROOT):
    annotations=[]
    for r in range(2):
        path=old.RESULTS/f"locality{r}.jsonl.gz"
        items=data(path)
        refs=verify(items)
        for model,docs in refs.items():
            annotations.append(dict(model=model,run=r,phase="lookup",docs=docs,file=path.name,
                                    sha=sha256(path.read_bytes()).hexdigest()))
            p=old.RESULTS/f"{model}{r}.jsonl.gz"
            x=data(p)[1]
            assert x["model"]==model and len(x["docs"])==24
            annotations.append(dict(model=model,run=r,phase="selection",docs=x["docs"],file=p.name,
                                    sha=sha256(p.read_bytes()).hexdigest()))
    for (model,),groups in by(annotations,("model",)).items():
        assert len({d for g in groups for d in g["docs"]})==96
    write_csv(dest/"historical_folds.csv",[
        {**q,"docs":len(q["docs"]),"ordered_ids_sha":sha256("|".join(q["docs"]).encode()).hexdigest()}
        for q in annotations])
    rows=list(historic.locality(old.RESULTS))
    assert len(rows)==2*2*3*6*3*6
    old.save(dest/"historical_locality.csv",rows)
    print(len(rows),"historical locality summaries")


if __name__=="__main__":
    report()
