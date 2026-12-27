"""Read U3 cutoff certificates. Numeric checks only, no threshold changes in U."""
from collections import Counter
from itertools import product

from .build import RESULTS
from .design import read
from .graph_report import ROOT, by
from .mix_design import DATA,B,SETS,seed
from .stats import data,flatten_hw,write_csv
from .support_prefix import SCALE,BASE,STEPS,ULP,threshold,validate

LABELS=("reference","old","new")
XORS=tuple(t+"_xor" for t in LABELS)
FLAGS=(*XORS,"oracle_old","oracle_new","old_new",*(k+"_order" for k in LABELS),
       *(k+"_rev_xor" for k in LABELS),"decimal_xor")
WIDTH=152064


def hashes(entry):
    for k in ("inputs","logits","probabilities"):
        assert len(entry[k])==64 and int(entry[k],16)>=0


def distance(n,m,d):
    assert 0<=n<=WIDTH and 0<=m<=WIDTH and 0<=d<=WIDTH
    assert abs(n-m)<=d<=min(n+m,2*WIDTH-n-m) and (n+m-d)%2==0


def check(x):
    """Inspect integer bracket certificates and the cardinalities of compared masks."""
    validate(x)
    decimal=x["decimal"]
    validate(decimal)
    assert decimal["limit"]==(4*SCALE+4)//5
    offset=x["step"]
    assert offset in STEPS and x["limit"]==BASE+ULP*offset
    assert x["previous_fp"]<threshold(offset)<=x["cross_fp"] and x["cutoff_fp"]>0
    assert 0<=x["rank"]<x["reference_size"]<=WIDTH
    assert abs(x["reference_size"]-x["count"])==x["reference_xor"]
    # Vocabulary reversal does not alter sorted probability values.
    assert x["reference_order"]==0
    for k in LABELS:
        assert 0<=x[k+"_mass"]<1e-3 and x[k+"_size"]>0
        distance(x[k+"_size"],x["count"],x[k+"_xor"])
        distance(x[k+"_rev_size"],x["count"],x[k+"_rev_xor"])
        distance(x[k+"_size"],x[k+"_rev_size"],x[k+"_order"])
    for name,a,b in (("oracle_old","reference","old"),("oracle_new","reference","new"),("old_new","old","new")):
        distance(x[a+"_size"],x[b+"_size"],x[name])
        assert abs(x[a+"_xor"]-x[b+"_xor"])<=x[name]<=x[a+"_xor"]+x[b+"_xor"]
    assert (decimal["count"]-x["count"])*(decimal["limit"]-x["limit"])>=0
    out={k:t for k,t in x.items() if k not in ("s","kind","decimal")}
    out.update(p=threshold(offset),decimal_size=decimal["count"],decimal_xor=abs(x["count"]-decimal["count"]),
               below_ulp=(x["prior"]-x["limit"])/ULP,through_ulp=(x["bound"]-x["limit"])/ULP,
               residual_ulp=min(x["limit"]-x["prior"],x["bound"]-x["limit"])/ULP,
               cutoff=x["units"]/SCALE,fp_rank=x["rank"]+1,
               top=int(all(x[k+"_top"] for k in LABELS)))
    out["all_equal"]=int(not any(out[k] for k in XORS))
    return out


def observations(records):
    u=[t for t in records if t["kind"]=="boundary"]
    assert len(u)==B*SETS*16*len(STEPS)
    assert {(t["group"],t["slot"],t["row"],t["step"]) for t in u}==set(product(range(SETS),range(B),range(16),STEPS))
    for seq,items in by(u,("group","slot","row")).items():
        assert [x["step"] for x in items]==list(STEPS)
        assert all(x["decimal"]==items[0]["decimal"] for x in items)
        for name in ("count","reference_size"):
            assert all(a[name]<=b[name] for a,b in zip(items,items[1:]))
        yield from (check(t) for t in items)


def tie(batch,observed,source):
    hashes(batch)
    assert batch["inputs"]==source
    assert set(batch["graph"])=={"old","aa","new"}
    for arm,val in sorted(batch["graph"].items()):
        q=[t for t in observed if t["arm"]==arm and t["endpoint"]==0]
        assert len(q)==3 and {t["stage"] for t in q}=={"before","last","after"}
        yield dict(group=batch["group"],slot=batch["slot"],arm=arm,inputs=source,
                   logits=batch["logits"],probabilities=batch["probabilities"],
                   replay=int(val["valid"]),checks=len(q),reproduced=sum(val["valid"]==t["valid"] for t in q),
                   same_summary=sum(val[k]==t[k] for t in q for k in ("reference","pair")),
                   ref_xor=val["reference"]["support_xor"],ref_max=val["reference"]["max_abs"],
                   pair_xor=val["pair"]["support_xor"],pair_max=val["pair"]["max_abs"])


def parse(root,r):
    original=data(root/"mix"/f"qwen-{r}.jsonl.gz")
    blocks=by([t for t in original if t["kind"]=="check"],("group","slot"))
    inputs={(t["group"],i):val for t in original if t["kind"]=="resident" for i,val in enumerate(t["inputs"])}
    rows=data(root/"mix_support"/f"qwen-{r}.jsonl.gz")
    assert rows[0]["seed"]==original[0]["seed"]==seed("qwen",r)
    assert tuple(rows[1]["steps"])==STEPS and rows[1]["scale"]==SCALE
    assert all(t["model"]=="qwen" and t["run"]==r and t["kind"]!="time" for t in rows[1:-1])
    assert all(h["other"]==0 for h in flatten_hw(rows))
    assert all(original[1][k]==rows[1][k] for k in ("paths","versions","trace","model_info","source"))
    replay={(t["group"],t["slot"]):t for t in rows if t["kind"]=="replay"}
    direct={(t["group"],t["slot"]):t["checks"] for t in rows if t["kind"]=="direct"}
    assert replay.keys()==direct.keys()==blocks.keys()==inputs.keys()
    entries=list(observations(rows))
    summaries=[]
    zero=by((t for t in entries if not t["step"]),("group","slot"))
    for key in sorted(replay):
        for rec in tie(replay[key],blocks[key],inputs[key]):
            k=rec["arm"]
            if k!="aa":
                v=direct[key][k]
                rec.update(direct_valid=int(v["passed"]),direct_xor=v["support_xor"],
                           direct_max=v["max_abs"],direct_equal=int(v["exact"]))
                u=zero[key]
                # Compare support disagreements even in case a direct result differs.
                value=sum(t["oracle_"+k] for t in u)
                assert abs(value-rec["ref_xor"])<=rec["direct_xor"]
            summaries.append(dict(run=r,**rec))
    assert len(summaries)==96
    return summaries,entries


def summary(cells):
    for (j,),g in sorted(by(cells,("step",)).items()):
        out=dict(step=j,p=threshold(j),rows=len(g),tied=sum(t["equal"]>1 for t in g),
                 equal=sum(t["all_equal"] for t in g),top=sum(t["top"] for t in g),
                 close=sum(t["residual_ulp"]<=1 for t in g))
        for name in FLAGS:
            out[name+"_rows"]=sum(t[name]>0 for t in g)
            out[name+"_total"]=sum(t[name] for t in g)
        yield out


def main(root=RESULTS,dest=ROOT):
    runs=[parse(root,r) for r in range(3)]
    q=[v for g,_ in runs for v in g]
    x=[v for _,g in runs for v in g]
    ids={(int(v["run"]),int(v["group"]),int(v["slot"]),int(v["i"])):v for v in read(DATA) if v["model"]=="qwen"}
    assert len(ids)==1536
    for v in x:
        u=ids[v["run"],v["group"],v["slot"],v["row"]]
        v["window"]=u["sha"]
    assert len({(v["window"],v["step"]) for v in x})==len(x)==len(ids)*len(STEPS)
    sums=list(summary(x))
    for tag,z in (("batches",q),("boundary",x),("summary",sums)):
        write_csv(dest/f"support_{tag}.csv",z)
        print(tag,len(z))
    for t in sums:
        print(t["step"],*(t[k+"_rows"] for k in FLAGS))


if __name__=="__main__":
    main()
