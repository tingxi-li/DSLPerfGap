"""O2. Inspect the full interaction without treating multiple runs as different workloads."""
from argparse import ArgumentParser
from pathlib import Path
from statistics import median

import numpy as np

from .build import RESULTS
from .graph_report import ROOT,by
from .packing_check import parse,preflight
from .packing_design import PATTERNS,factorial
from .stats import bound,pair,write_csv

FAMILY=104*2*2
CORNERS=(
    ("packing","fixed",0,1),("packing","rotated",2,3),
    ("rotation","packed",0,2),("rotation","interleaved",1,3),
)


def contrast(ratio):
    assert (ratio>0).all() and len(ratio)==31
    return dict(ratio=float(np.median(ratio)),lower=bound(ratio,2),upper=-bound(-ratio,2))


def rates(samples):
    x={}
    for key in ("old","new"):
        x[key]=[samples[name,key] for name in PATTERNS]
    x["relative"]=[b/a for a,b in zip(x["old"],x["new"],strict=True)]
    for key,(a,b,c,d) in x.items():
        for term,level,i,j in CORNERS:
            yield dict(series=key,factor=term,level=level,**contrast(x[key][j]/x[key][i]))
        yield dict(series=key,factor="interaction",level="all",**contrast(d*a/(b*c)))


def scores(samples):
    for label in PATTERNS:
        a=samples[label,"old"]
        for arm in ("aa","new"):
            b=samples[label,arm]
            ratio=b/a
            change=b-a
            v=pair(a,b)
            v.update(contrast(ratio),lower_us=bound(change,2),upper_us=-bound(-change,2),
                     adj_lo=bound(ratio,FAMILY),adj_hi=-bound(-ratio,FAMILY))
            yield dict(pattern=label,arm=arm,**v)


def aggregate(rows,primary):
    x,y,z=sorted(rows,key=lambda t:t["run"])
    assert [v["run"] for v in (x,y,z)]==[0,1,2]
    lo=min(y["lower"],z["lower"])
    hi=max(y["upper"],z["upper"])
    result=dict(lower=lo,upper=hi,harm=int(lo>1.2),gain=int(hi<1/1.1),
                up=int(lo>1),down=int(hi<1))
    for k in (("ratio","old_us","new_us","delta") if primary else ("ratio",)):
        result[k]=median(t[k] for t in rows)
        result.update({k+str(j):u[k] for j,u in enumerate((x,y,z))})
    if primary:
        result["strict_harm"]=int(min(y["adj_lo"],z["adj_lo"])>1.20)
        result["strict_gain"]=int(max(y["adj_hi"],z["adj_hi"])<1/1.10)
        result["harm2"]=int(lo>1.2 and min(y["lower_us"],z["lower_us"])>2)
        result["gain2"]=int(hi<1/1.1 and max(y["upper_us"],z["upper_us"])< -2)
    return result


def combine(records,cols,primary):
    result=[]
    for idx,group in sorted(by(records,("index",*cols)).items()):
        q=factorial()[idx[0]]
        z=aggregate(group,primary)
        result.append(dict(**q,**dict(zip(cols,idx[1:],strict=True)),**z))
    return result


def summary(cells):
    d={(z["index"],z["pattern"],z["arm"]):z for z in cells}
    for q in factorial():
        row=q.copy()
        old=[d[q["index"],k,"aa"] for k in PATTERNS]
        profiles=[d[q["index"],k,"new"] for k in PATTERNS]
        row.update(aa_harm=sum(z["harm"] for z in old),aa_gain=sum(z["gain"] for z in old),
                   aa_max=max(abs(z["ratio"+i]-1) for z in old for i in ("1","2")))
        for p,v in zip(PATTERNS,profiles,strict=True):
            row[p]=v["ratio"]
        for prefix,loss,gain in (("","harm","gain"),("abs_","harm2","gain2"),
                                  ("adj_","strict_harm","strict_gain")):
            code=["H" if v[loss] else "G" if v[gain] else "." for v in profiles]
            row[prefix+"signs"]="".join(code)
            row[prefix+"opposite"]=int("G" in code and "H" in code)
            for term,level,i,j in CORNERS:
                row[prefix+term+"_"+level]=int({code[i],code[j]}=={"G","H"})
        yield row


def main(root=RESULTS,dest=ROOT):
    design,runs,changes=[],[],[]
    for r in range(3):
        for q,a,s in parse(root/"packing",root,r):
            if r==0:
                design.extend({**q,**a[p]} for p in PATTERNS)
            runs.extend(dict(**q,run=r,**t) for t in scores(s))
            changes.extend(dict(**q,run=r,**t) for t in rates(s))
    cells=combine(runs,("pattern","arm"),True)
    effects=combine(changes,("series","factor","level"),False)
    summaries=list(summary(cells))
    assert (len(design),len(cells),len(effects),len(summaries))==(104,208,390,26)
    for name,v in dict(inputs=design,runs=runs,changes=changes,cells=cells,
                       effects=effects,summary=summaries).items():
        write_csv(dest/f"packing_{name}.csv",v)
    print("O2 25 factorial settings and one placebo, opposite outcomes",
          [sum(z[p+"opposite"] for z in summaries if z["d"]>1) for p in ("","abs_","adj_")])


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("--smoke",type=Path)
    args=p.parse_args()
    if args.smoke:
        preflight(args.smoke)
    else:
        main()
