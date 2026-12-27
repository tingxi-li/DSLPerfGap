"""Separate absolute lookup sensitivity from changes of the paired effect. INDEX.md."""
from statistics import median

from .build import RESULTS
from .graph_report import N,ROOT,by,cluster,extract
from .stats import data,write_csv

META=("pr","model","batch","length")
REQ=META+("run","request")
IDS=REQ+("pattern",)
CASE=META+("rank","prep","pattern")
DIST=("real","relabel","shuffle","sort","uniform","distinct","hot64","one")
METRICS=("old","new","aa","stock","effect","alternate","duplicate")


def placement(prefix,info):
    n=prefix["batch"]*prefix["length"]
    record=dict(prefix,**{k:info[k] for k in ("distinct","peak_count","immediate","sumsq","spread")})
    assert 1<=record["distinct"]<=n and 1<=record["peak_count"]<=n
    assert n<=record["sumsq"]<=n*n
    record["concentration"]=record["sumsq"]/(n*n)
    if "counts" in info:
        counts=info["counts"]
        assert len(counts)==8 and min(counts)>=0 and sum(counts)==n
        record.update(busiest=max(counts)/n,rank_hhi=sum(x*x for x in counts)/n**2,
                      **{f"r{i}":v for i,v in enumerate(counts)})
    return record


def invariant(group,ranked):
    rows={r["pattern"]:r for r in group}
    assert len(group)==len(rows)
    assert set(rows)==({"real","relabel"} if ranked else set(DIST))
    r=rows["real"]
    n=r["length"]*r["batch"]
    def freq(t):
        return (t["distinct"],t["peak_count"],t["sumsq"])
    assert freq(r)==freq(rows["relabel"]) and r["immediate"]==rows["relabel"]["immediate"]
    if not ranked:
        assert freq(r)==freq(rows["sort"])==freq(rows["shuffle"])
        assert rows["sort"]["immediate"]==n-r["distinct"]
        assert freq(rows["one"])==(1,n,n*n)
        assert freq(rows["distinct"])==(n,1,n)
        assert freq(rows["hot64"])==(64,n//64,n*n//64)


def estimates(samples):
    a=samples["old"]
    b=samples["new"]
    c=samples["aa"]
    assert len(a)==31 and all(len(t)==31 and min(t)>0 for t in samples.values())
    def ratio(v,w):
        return median(x/y for x,y in zip(v,w,strict=True))
    return {**{k:median(v) for k,v in samples.items()}, "effect":ratio(b,a),
            "alternate":ratio(b,c),"duplicate":ratio(c,a)}


def samples_of(study,files):
    ranked=study=="rank_local"
    whole=[]
    placements=[]
    for f in files:
        raw=data(f)
        base=raw[1]
        assert not base["smoke"] and base["pr"] in ((30948,) if ranked else (1046,4579))
        rqs,checks,trace=[],[],[]
        extract(study,raw,rqs,checks,trace)
        assert checks and all(c["valid"] and c["exact"] for c in checks)
        if not ranked:
            assert len(trace)==3 and all(x["site"]=="model.embed_tokens" for x in trace)
        index={}
        checked={}
        fresh=set()
        for r in raw:
            if not r.get("pattern"):
                continue
            info=dict(pr=r["pr"],model=r["mode" if ranked else "model"],batch=r.get("batch",1),
                      length=r["length"],run=r["run"],request=r["request"],pattern=r["pattern"])
            key=tuple(info[k] for k in IDS)
            if r["kind"] in ("pattern","placement"):
                assert key not in index
                item=placement(info,r)
                index[key]=item
                placements.append(item)
            if r["kind"]=="combined":
                assert ranked and r["passed"] and key not in fresh
                fresh.add(key)
            if r["kind"]!="time":
                continue
            assert r["phase"]==("rank" if ranked else "lookup")
            rank=r.get("rank")
            if ranked:
                assert r["owned"]==index[key][f'r{rank}']
            assert set(r["samples"])==({"old","new","aa"} if ranked else {"old","new","aa","stock"})
            vals=estimates(r["samples"])
            assert r["inner"]==1 and len(r["order"])==31
            k=(key,rank,r["prep"])
            assert k not in checked
            checked[k]=vals["effect"]
            whole.append(dict(**info,rank=rank,prep=r["prep"],owned=r.get("owned"),**vals))
        if ranked:
            assert fresh==index.keys()
        else:
            assert not fresh
        assert len(index)==3*N*(2 if ranked else 8)
        assert len(checked)==2*len(index)*(8 if ranked else 1)
        for x in rqs:
            if not x["pattern"] or x["arm"]!="new":
                continue
            key=(x["pr"],x["mode" if ranked else "model"],x.get("batch",1),x["length"],
                 x["run"],x["request"],x["pattern"])
            assert checked.pop((key,x.get("rank"),x["prep"]))==x["ratio"]
        assert not checked
        for rows in by(list(index.values()),REQ).values():
            invariant(rows,ranked)
    return whole,placements


def ratios(rows):
    keys=REQ+("rank","prep")
    for fields,members in by(rows,keys).items():
        entries={x["pattern"]:x for x in members}
        assert len(entries)==len(members)
        base=entries["real"]
        for pattern,x in entries.items():
            if pattern=="real":
                continue
            change={k:x[k]/base[k] for k in METRICS if k in x}
            yield dict(zip(keys,fields),pattern=pattern,**change,
                       effect_real=base["effect"],effect_test=x["effect"],
                       old_change=x["old"]-base["old"],new_change=x["new"]-base["new"],
                       delta_change=(x["new"]-x["old"])-(base["new"]-base["old"]))


def summarize(rows,metric):
    groups=by(rows,("run",))
    out={}
    intervals=[]
    for r in (0,1,2):
        members=groups[r,]
        assert sorted(u["request"] for u in members)==list(range(N))
        mid,low,high=cluster([u[metric] for u in members])
        out[metric+str(r)]=mid
        if r:
            intervals.append((mid,low,high))
    out.update({metric:median(i[0] for i in intervals),metric+"_lo":min(i[1] for i in intervals),
                metric+"_hi":max(i[2] for i in intervals)})
    return out


def sign(lo,hi,factor):
    assert 0<lo<=hi and factor>1
    return 1 if lo>factor else -1 if hi<1/factor else 0


def differences(values):
    quantities=METRICS+("effect_real","effect_test","old_change","new_change","delta_change")
    for key,obs in by(values,CASE).items():
        record=dict(zip(CASE,key))
        assert len(obs)==N*3
        for metric in quantities:
            if metric in obs[0]:
                record.update(summarize(obs,metric))
        record["both_lo"]=min(record[k+"_lo"] for k in ("effect","alternate"))
        record["both_hi"]=max(record[k+"_hi"] for k in ("effect","alternate"))
        for k in (*METRICS,"both"):
            if k+"_lo" in record:
                for p in (10,20):
                    record[k+"_x"+str(p)]=sign(record[k+"_lo"],record[k+"_hi"],1+p/100)
        yield record


def rank_maximum(rows,placements):
    tags={tuple(q[k] for k in IDS):q for q in placements}
    for key,obs in by(rows,IDS+("prep",)).items():
        assert sorted(q["rank"] for q in obs)==list(range(8))
        info=tags[key[:-1]]
        old,new,aa=[max(q[k] for q in obs) for k in ("old","new","aa")]
        fastest=min(q["new"] for q in obs)
        yield dict(zip(IDS+("prep",),key),busiest=info["busiest"],rank_hhi=info["rank_hhi"],
                   old=old,new=new,aa=aa,ratio_max=new/old,alt_max=new/aa,
                   spread_new=new/fastest)


def rank_report(raw):
    fields=META+("prep","pattern")
    for key,obs in by(raw,fields).items():
        rec=dict(zip(fields,key))
        for metric in ("busiest","rank_hhi","old","new","aa","ratio_max","alt_max","spread_new"):
            rec.update(summarize(obs,metric))
        yield rec


def report(root=RESULTS,dest=ROOT):
    panels=[]
    for study in ("lookup","rank_local"):
        paths=sorted(p for p in (root/study).glob("*.jsonl.gz") if not p.name.startswith("grid-"))
        assert len(paths)==(12 if study=="lookup" else 6)
        counts,layout=samples_of(study,paths)
        raw=list(ratios(counts))
        out=list(differences(raw))
        assert len(out)==(12*2*7 if study=="lookup" else 6*2*8)
        print(study,len(out),"interaction changes > 1.10, both baselines",
              sum(bool(q["both_x10"]) for q in out))
        panels.extend(out)
        write_csv(dest/f"{study}_patterns.csv",layout)
        write_csv(dest/f"{study}_index_changes.csv",raw)
        if study=="rank_local":
            maxima=list(rank_maximum(counts,layout))
            write_csv(dest/"rank_max_requests.csv",maxima)
            write_csv(dest/"rank_max_summary.csv",list(rank_report(maxima)))
    write_csv(dest/"index_effect.csv",panels)


if __name__=="__main__":
    report()
