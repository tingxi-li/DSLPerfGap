"""Subset audit of matched width changes in M2e."""
from itertools import product
from statistics import mean,median

from .decode_heads_design import COUNTS,LAYOUTS,LENGTHS,SHAPES,Shape
from .decode_split_report import stable,direction
from .design import read
from .graph_report import ROOT,by
from .stats import write_csv


def intersection(cells):
    """Every shape and layout must be valid and exact on a request."""
    groups=by(cells,("n","run","request"))
    for (n,r,i),rows in sorted(groups.items()):
        assert len({t["doc"] for t in rows})==1 and len({t["source"] for t in rows})==1
        assert len(rows)==len(SHAPES) and {t["code"] for t in rows}==set(SHAPES)
        original=rows[0]["source"]
        exact=sum(int(t["projected_exact"]) for t in rows)
        same=sum(t["projected"]==original for t in rows)
        valid=min(int(t["valid"]) and int(t["anchor_valid"]) for t in rows)
        assert same<=exact
        yield dict(n=n,run=r,request=i,doc=rows[0]["doc"],valid=valid,exact=exact,same=same,
                   all_exact=int(valid and exact==len(rows)),max_l2=max(float(t["parent_l2"]) for t in rows))


def acc(seq,allowed):
    groups=by([v for v in seq if (v["run"],v["request"]) in allowed],("run",))
    assert sum(map(len,groups.values()))==len(allowed)
    vals=[float(t["delta"]) for a,g in groups.items() if a!=("0",) for t in g]
    if not vals or not (("1",) in groups and ("2",) in groups):
        return None,None,None
    center=mean(median(float(t["delta"]) for t in groups[r,]) for r in ("1","2"))
    return center,min(vals),max(vals)


def controls(g,allowed):
    for (r,k),q in by(g,("run","contrast")).items():
        if r=="0" or k not in ("low_dup","high_dup"):
            continue
        selected=[t for t in q if (r,t["request"]) in allowed]
        if not selected or not stable({v:median(float(t[v]) for t in selected) for v in ("delta","ratio")}):
            return False
    return True


def estimate(cells,docs,pairs,changes,summary,widths):
    included={n:{(u["run"],u["request"]) for u in docs if u["n"]==n and u["all_exact"]}
              for n in map(str,LENGTHS)}
    grid=by(cells,("n","code"))
    kept=by([i for i in pairs if i["reference"]=="0"],("n","code"))
    full={(v["n"],v["code"]):v for v in summary if v["contrast"]=="balance"}
    prior={(v["n"],v["source"],v["target"]):v for v in widths if v["axis"]=="width"}
    raw=by([v for v in changes if v["axis"]=="width"],("n","source","target"))
    for n,m,k in product(map(str,LENGTHS),LAYOUTS,COUNTS):
        a,b=(Shape(m,16,k,d).name for d in (64,128))
        eligible=included[n]
        cnt=[sum(z==str(r) for z,i in eligible) for r in range(3)]
        defined=min(cnt)>=3
        t=prior[n,a,b]
        val=int(t["valid"])
        steady=int(t["stable"])
        exact=min(int(q["projected_exact"]) for name in (a,b) for q in grid[n,name])
        result=dict(n=n,layout=m,k=k,source=a,target=b,n0=cnt[0],n1=cnt[1],n2=cnt[2],
                    valid=val,stable=steady,complete=exact,all_eligible=val and steady and exact,
                    enough=int(defined))
        for label,name in (("narrow",a),("wide",b),("difference",None)):
            if name:
                fullrow=full[n,name]
                values=kept[n,name]
                steady=steady and int(controls(values,eligible))
                seq=[v for v in values if v["contrast"]=="balance"]
            else:
                fullrow=t
                seq=raw[n,a,b]
            allval=float(fullrow["delta"])
            assert len(seq)==15
            assert abs(acc(seq,{(v["run"],v["request"]) for v in seq})[0]-allval)<1e-8
            u,l,h=acc(seq,eligible)
            result.update({label:allval,label+"_exact":u,label+"_lo":l,label+"_hi":h,
                           label+"_shift":u-allval if u is not None else None})
        result["subset_stable"]=steady
        for label in ("narrow","wide","difference"):
            result[label+"_sign"]=direction(val,steady,result[label+"_lo"],result[label+"_hi"],0) if defined else "too_few"
        yield result


def main(dest=ROOT):
    def tab(s):
        return read(dest/("decode_heads_"+s+".csv"))
    cells=tab("checks")
    docs=list(intersection(cells))
    rows=list(estimate(cells,docs,tab("pairs"),tab("changes"),tab("summary"),tab("crossed")))
    assert len(docs)==45 and len(rows)==18
    write_csv(dest/"head_exact_documents.csv",docs)
    write_csv(dest/"head_exact_widths.csv",rows)
    print("All fourteen exact",sum(v["all_exact"] for v in docs),"of",len(docs))
    print("Both exact through all fifteen",sum(v["all_eligible"] for v in rows),"of",len(rows))


if __name__=="__main__":
    main()
