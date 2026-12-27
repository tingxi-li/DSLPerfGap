"""CPU integrity checks, effects and interactions for NMS_RANK.md."""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
from statistics import mean

import numpy as np

from .build import RESULTS
from .graph_report import by
from .nms_design import REPEATS
from .nms_rank_design import (ARMS,CELLS,CONTRASTS,EDGES,FAMILY,KEY,PHASES,RANK,arms,bits,frame,
                              grid,record,seed,tag)
from .nms_report import decision
from .nms_validate import source
from .stats import interval, pair, write_csv


def changes(values):
    assert set(values)==set(CELLS)
    out={k:values[CELLS[j]]/values[CELLS[i]] for k,(i,j) in EDGES.items()}
    out["interaction"]=out["score_below"]/out["score_equal"]
    return out


def affected(name):
    if name in CELLS:
        return (name,)
    if name in EDGES:
        return tuple(CELLS[i] for i in EDGES[name])
    assert name=="interaction"
    return CELLS


def reduce_block(samples,valid,labels,smoke):
    rank = 1 if smoke else RANK
    obs={k:np.asarray(v,dtype=float) for k,v in samples.items()}
    assert set(obs)==set(arms()) and all(np.isfinite(v).all() and (v>0).all() for v in obs.values())
    vals={}
    stable={}
    cert={}
    for v in CELLS:
        old,aa,new=(obs[tag(v,k)] for k in ARMS)
        repeat=pair(old,aa)
        stable[v]=bool(1/1.05<=repeat["ratio"]<=1.05 or abs(repeat["delta"])<2)
        cert[v]=dict(aa=repeat["ratio"],aa_us=repeat["delta"])
        for o in ("host","host_aa"):
            x=obs[tag(v,o)]
            vals.setdefault(o,{})[v]=new/x
            pref="" if o=="host" else "dup_"
            cert[v].update({pref+k:w for k,w in pair(x,new).items()
                            if k in ("old_us","new_us","delta","delta_lo","delta_hi")})
    for series in vals.values():
        series.update(changes(series))
    for name in (*CELLS,*CONTRASTS):
        group=affected(name)
        row=dict(**labels,name=name,valid=int(all(valid[k] for k in group)),
                 stable=int(all(stable[k] for k in group)),active=1,rank=rank,
                 **cert.get(name,{}))
        for idx,source_name in enumerate(("host","host_aa")):
            values=vals[source_name][name]
            point,lo,hi=interval(values)
            y=np.sort(values)
            extra=dict(ratio=point,lo=lo,hi=hi,order_lo=float(y[rank-1]),order_hi=float(y[-rank]))
            row.update({("dup_" if idx else "")+k:v for k,v in extra.items()})
        yield row


def inspect(row, item):
    assert item["exact"]==(item["indices"]==row["expected"])
    if item["exact"]:
        assert item["same_set"] and item["kept"]==row["kept"]
    return item["exact"]


def block(records,n,size,run,smoke,output):
    assert len(records)==8
    assert all(t["n"]==n and t["size"]==size for t in records)
    first = records[0]
    assert sorted(first["phases"])==sorted(PHASES)
    boxes,variants = frame(n,size,3 if smoke else run)
    expected = {k:record(n,size,k,boxes,x,bits(n,size,k)) for k,x in variants.items()}
    assert expected==first["variants"]
    output["inputs"].extend(dict(run=run,**x) for x in expected.values())
    for i,p in enumerate(first["phases"]):
        pre,timer,post = records[1+3*i:4+3*i]
        assert [z["kind"] for z in (pre,timer,post)]==["check","time","check"]
        assert all(z["phase"]==p for z in (pre,timer,post))
        assert pre["when"]=="before" and post["when"]=="after"
        base = dict(n=n,size=size,run=run,phase=p)
        valid = dict.fromkeys(CELLS,True)
        for q in (pre,post):
            assert sorted(q["actual"])==sorted(arms()) and set(q["reference"])==set(CELLS)
            state={}
            for v in CELLS:
                for arm in ("stock",*ARMS):
                    x = q["reference"][v] if arm=="stock" else q["actual"][tag(v,arm)]
                    ok=inspect(expected[v],x)
                    output["checks"].append(dict(**base,name=v,arm=arm,when=q["when"],
                                                valid=int(ok),same_set=int(x["same_set"]),kept=x["kept"]))
                    state[v,arm]=ok
                    valid[v] &= ok
            assert q["valid"]==all(state.values())
        repeats=3 if smoke else REPEATS
        assert len(timer["order"])==repeats
        assert all(sorted(z)==sorted(arms()) for z in timer["order"])
        assert timer["warm"]==(1 if smoke else 3)
        assert timer["inner"]==1 and timer["wall_s"]>0
        assert all(len(z)==repeats for z in timer["samples"].values())
        output["runs"].extend(reduce_block(timer["samples"],valid,base,smoke))


def combine(samples):
    for keys,items in sorted(by(samples,KEY).items()):
        screen,*test=sorted(items,key=lambda v:v["run"])
        row=dict(zip(KEY,keys))
        row.update(kind="paired" if row["name"] in CELLS else "relative",
                   valid=min(t["valid"] for t in items),stable=min(t["stable"] for t in test),
                   ratio=mean(t["ratio"] for t in test),screen=screen["ratio"],
                   first=test[0]["ratio"],second=test[1]["ratio"],first_aa=test[0].get("aa"),
                   second_aa=test[1].get("aa"),label=decision(items),strict=decision(items,"order_"))
        for col,fn in (("lo",min),("hi",max),("order_lo",min),("order_hi",max)):
            row[col]=fn(t[k+col] for t in test for k in ("","dup_"))
        if row["kind"]=="paired":
            for field in ("old_us","new_us","delta"):
                row[field]=mean(t[field] for t in test)
            floor=min(t[k+"delta_lo"] for t in test for k in ("","dup_"))
            row.update(delta_lo=floor,material=int(row["label"]=="loss" and floor>2))
        yield row


def reversals(effects):
    for names,panel in sorted(by(effects,KEY[:3]).items()):
        index={x["name"]:x for x in panel}
        assert len(index)==len(panel)==len(CELLS)+len(CONTRASTS)
        for edge,(i,j) in EDGES.items():
            a,b=index[CELLS[i]],index[CELLS[j]]
            def flip(k):
                return int({a[k],b[k]}=={"gain","loss"})
            yield dict(**dict(zip(KEY[:3],names)),edge=edge,start=CELLS[i],stop=CELLS[j],
                       a=a["label"],b=b["label"],ratio_a=a["ratio"],ratio_b=b["ratio"],
                       relative=index[edge]["ratio"],shift=index[edge]["label"],
                       reversal=flip("label"),strict=flip("strict"),
                       up=int(a["label"]=="gain" and b["label"]=="loss"))


def summarize(pairs):
    for (phase,edge),group in sorted(by(pairs,("phase","edge")).items()):
        good=[x for x in group if set((x["a"],x["b"]))<={"loss","gain","open"}]
        assert len(group)==len(list(grid()))
        yield dict(phase=phase,edge=edge,planned=len(group),usable=len(good),
                   reversals=sum(q["reversal"] for q in group),strict=sum(q["strict"] for q in group),
                   to_loss=sum(q["up"] for q in group),
                   increasing=sum(t["shift"]=="loss" for t in good),
                   decreasing=sum(t["shift"]=="gain" for t in good))


def collect(folder,smoke=False):
    output={k:[] for k in ("inputs","checks","runs")}
    for r in range(1 if smoke else 3):
        parts=source(folder/f"cases-{r}.jsonl.gz",dict(smoke=smoke,pr=8766,run=r),
                     seed(3 if smoke else r),True)
        idx = {(a[0]["n"],a[0]["size"]):a for a in parts}
        assert len(idx)==len(parts) and set(idx)==set(grid(smoke))
        for n,size in grid(smoke):
            block(idx[n,size],n,size,r,smoke,output)
    return output


def main(smoke=None):
    out=collect(smoke or RESULTS/"nms_rank",bool(smoke))
    print("Eligibility", Counter(t["valid"] for t in out["checks"]))
    if smoke:
        assert all(t['valid'] for t in out['checks'])
        return
    out["effects"]=list(combine(out["runs"]))
    out["reversals"]=list(reversals(out["effects"]))
    out["summary"]=list(summarize(out["reversals"]))
    assert len(out["effects"])*8==FAMILY
    for k,v in out.items():
        write_csv(RESULTS/"tables"/f"nms_rank_{k}.csv",v)
        print(k,len(v))


if __name__=="__main__":
    parser=ArgumentParser()
    parser.add_argument("--smoke",type=Path)
    main(parser.parse_args().smoke)
