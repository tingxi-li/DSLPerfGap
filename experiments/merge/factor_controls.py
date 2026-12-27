"""Joint sign sensitivity for fixed-tensor and equal-count interventions."""
from collections import defaultdict
from fractions import Fraction
from math import comb, isclose, isfinite
from statistics import median

from .build import RESULTS
from .design import read
from .graph_report import ROOT
from .stats import data, write_csv

CELLS = {"divisibility":64, "tile":24}
ARMS = {
    "divisibility": (("fixed","omit"), ("eight","eight_omit")),
    "tile": (("large","largexyn"), ("small","smallxyn")),
}
LOCATION = {"position":("early","late"), "width":("small","wide"),
            "screen":("best","worst"), "residual":("small","wide")}
REFERENCES = ("old","aa")
ENDPOINTS = (sum(CELLS.values())*2*3*2*2,8*(len(LOCATION)+1)*2*2)


def tail(n, rank):
    return Fraction(sum(comb(n,k) for k in range(rank)), 2**n)


def family():
    operator, deployment = ENDPOINTS
    bound = operator*tail(31,5)+deployment*tail(18,2)
    assert 0 < bound < Fraction(1,20)
    return bound


def measure(values, n, rank):
    assert len(values)==n and all(map(isfinite,values))
    ordered=sorted(values)
    return median(values),ordered[rank-1],ordered[-rank]


def compare(lo, hi, relative=True):
    assert lo<=hi
    negative,positive = (1/1.2,1.2) if relative else (-1,1)
    narrow_low,narrow_high = (1/1.1,1.1) if relative else (-1,1)
    if lo>positive:
        return "higher"
    if hi<negative:
        return "lower"
    if narrow_low<lo and hi<narrow_high:
        return "inside"
    return "open"


def check_time(rec, n):
    s = rec["samples"]
    assert rec["inner"]==1 and len(rec["order"])==n
    assert all(sorted(order)==sorted(s) for order in rec["order"])
    assert all(len(t)==n and all(v>0 and isfinite(v) for v in t) for t in s.values())


def ratios(samples, pairs):
    first,second = [[b/a for a,b in zip(samples[k],samples[l],strict=True)] for k,l in pairs]
    return first,second,[a/b for a,b in zip(first,second,strict=True)]


def operator_inputs(root,study,run):
    records=data(root/study/f"grid-{run}.jsonl.gz")
    is_gn=study=="divisibility"
    keys=("cpg","length","width","offset") if is_gn else ("m","center","n","offset")
    def key(t):
        return tuple(t[k] for k in keys)
    checks=[t for t in records if t["kind"]=="check"]
    assert all(t["passed" if is_gn else "valid"] for t in checks)
    meta=defaultdict(dict)
    if is_gn:
        for t in checks:
            meta[key(t)][t["arm"]]=t["launch"]
    else:
        for t in records:
            if t["kind"]=="launches":
                meta[key(t)]=t["info"]
    seen=set()
    for t in records:
        if t["kind"]!="time" or (not is_gn and t["offset"]>0):
            continue
        assert t["run"]==run and t["prep"] in ("evict","repeat")
        check_time(t,31)
        coords=key(t)
        layout=meta[coords]
        aligned=coords[2]%16==0
        same=[layout[base]["cubin"]==layout[omitted]["cubin"] for base,omitted in ARMS[study]]
        if not aligned:
            assert all(same)
        assert (coords,t["prep"]) not in seen
        seen.add((coords,t["prep"]))
        yield (*coords,t["prep"]),same,t["samples"]
    assert len(seen)==2*CELLS[study]


def operator_rows(root=RESULTS,dest=ROOT):
    for study,pairs in ARMS.items():
        keys=("cpg","length","width","offset") if study=="divisibility" else ("m","center","n","offset")
        source={(*(int(r[k]) for k in keys),r["prep"],int(r["run"]),r["baseline"],r["arm"]):r
                for r in read(dest/(study+"_runs.csv"))}
        estimates=defaultdict(dict)
        for run in range(3):
            for xy,same,z in operator_inputs(root,study,run):
                arms=ratios(z,pairs)
                for j,name in enumerate(("first","second","interaction")):
                    point,lo,hi=measure(arms[j],31,5)
                    if j<2 or study=="tile":
                        pair=pairs[j] if j<2 else ("no interaction","interaction")
                        ref=source[(*xy,run,*pair)]
                        assert ref["valid"]=="1" and isclose(point,float(ref["ratio"]),rel_tol=1e-12)
                    estimates[xy,name][run]=(point,lo,hi,sum(same))
        assert len(estimates)==CELLS[study]*2*3
        for ((groups,center,width,offset,prep),name),d in sorted(estimates.items()):
            assert sorted(d)==[0,1,2]
            lo=min(d[j][1] for j in (1,2))
            hi=max(d[j][2] for j in (1,2))
            t=dict(study=study,pr=1112 if study=="divisibility" else 2308,
                   cpg_or_rows=groups,length_or_center=center,width=width,offset=offset,prep=prep,
                   aligned=int(width%16==0),effect=name,ratio=median(v[0] for v in d.values()),
                   lower=lo,upper=hi,status=compare(lo,hi),identical_pairs=sum(v[3] for v in d.values()))
            for j,v in d.items():
                t.update({f"ratio{j}":v[0],f"lo{j}":v[1],f"hi{j}":v[2]})
            yield t


def contributions(z, ref):
    """Return one number per request. The two absolute values are taken after pairing."""
    t={}
    for name,(a,b) in LOCATION.items():
        delta=[z[b][i]-z[a][i] if name!="residual" else z["both"][i]-z[a][i]-z[b][i]+old
               for i,old in enumerate(z[ref])]
        t[name]=median(100*dt/base for dt,base in zip(delta,z[ref],strict=True))
    t["magnitude"]=abs(t["width"])-abs(t["position"])
    return t


def assignments(root,dest):
    stats={(r["model"],int(r["size"]),int(r["batch"]),r["kind"],r["a"],r["b"]):r
           for r in read(dest/"rollout_effects.csv")}
    assert len(stats)==128 and all(r["valid"]==r["stable"]==r["screen"]=="1" for r in stats.values())
    calls=defaultdict(dict)
    for model in ("resnet","bit","unet"):
        for j in range(3):
            records=data(root/"rollout"/f"{model}-{j}.jsonl.gz")
            assert all(t["passed"] for t in records if t["kind"]=="check")
            for t in records:
                if t["kind"]!="time":
                    continue
                assert (t["op"],t["model"],t["pr"],t["run"])==("gn",model,1112,j)
                check_time(t,11)
                key=model,t["size"],t["batch"]
                req=j,t["request"]
                assert req not in calls[key]
                calls[key][req]=t["samples"]
    assert len(calls)==8
    for (model,size,batch),requests in sorted(calls.items()):
        assert sorted(requests)==[(j,i) for j in range(3) for i in range(6)]
        base=(model,size,batch)
        k=int(stats[(*base,"placement","early","late")]["k"])
        meta=dict(model=model,size=size,batch=batch,k=k)
        for (j,i),z in sorted(requests.items()):
            for ref in REFERENCES:
                yield dict(**meta,run=j,request=i,ref=ref,**contributions(z,ref))


def deployment_rows(samples,dest):
    source=read(dest/"rollout_effects.csv")
    keyed={(t["model"],int(t["size"]),int(t["batch"]),t["kind"],t["a"],t["b"]):t for t in source}
    values=defaultdict(dict)
    for t in samples:
        base=t["model"],t["size"],t["batch"],t["k"]
        values[base][t["run"],t["request"],t["ref"]]=t
    assert len(values)==8
    for (model,size,batch,k),v in values.items():
        assert len(v)==36
        for effect in (*LOCATION,"magnitude"):
            r=dict(model=model,size=size,batch=batch,k=k,effect=effect)
            for ref in REFERENCES:
                xs=[v[j,i,ref][effect] for j in range(3) for i in range(6)]
                estimate,lo,hi=measure(xs,18,2)
                r.update({ref+"_pp":estimate,ref+"_lo":lo,ref+"_hi":hi})
                for j in range(3):
                    center=median(xs[6*j:6*j+6])
                    r[ref+"_fold"+str(j)]=center
                    if effect!="magnitude":
                        kind="interaction" if effect=="residual" else "placement"
                        t=keyed[model,size,batch,kind,*LOCATION[effect]]
                        assert int(t["l"])==k and int(t["k"])==k
                        assert isclose(float(t[ref+"_pp"+str(j)]),center,abs_tol=1e-10)
            lo=min(r["old_lo"],r["aa_lo"])
            hi=max(r["old_hi"],r["aa_hi"])
            yield dict(**r,lower=lo,upper=hi,status=compare(lo,hi,False),positive=int(lo>0))


def main(root=RESULTS,dest=ROOT):
    operators=list(operator_rows(root,dest))
    requests=list(assignments(root,dest))
    model=list(deployment_rows(requests,dest))
    assert (len(operators)*4,len(model)*4)==ENDPOINTS
    assert len(requests)==8*18*2
    print("Union upper bound",float(family()),"endpoints",sum(ENDPOINTS))
    for suffix,records in (("operators",operators),("inputs",requests),("deployments",model)):
        write_csv(dest/f"factor_controls_{suffix}.csv",records)


if __name__=="__main__":
    main()
