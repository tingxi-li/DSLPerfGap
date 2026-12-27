"""P. Include equivalence, uncertainty, order, paired noise and all negative controls."""
from argparse import ArgumentParser
from pathlib import Path
from statistics import median

from .build import RESULTS
from .gat_check import builds,parse,preflight
from .gat_design import grid
from .graph_report import ROOT,by
from .stats import write_csv

MARGINS=(1,2,5)


def confirm(xs,noise):
    a,b,c=sorted(xs,key=lambda z:z["run"])
    assert [x["run"] for x in (a,b,c)]==[0,1,2]
    if not all(t["valid"] for t in xs+noise):
        return dict(valid=0)
    z=dict(valid=1)
    for metric in ("delta","old_us","new_us","ratio"):
        z[metric]=median(x[metric] for x in xs)
        for x in xs:
            z[metric+str(x["run"])]=x[metric]
    lo=min(b["lower"],c["lower"])
    hi=max(b["upper"],c["upper"])
    strict=min(b["adj_lo"],c["adj_lo"])
    top=max(b["adj_hi"],c["adj_hi"])
    z.update(lower=lo,upper=hi,adj_lo=strict,adj_hi=top,slow=int(lo>1),fast=int(hi<1),
             low_us=min(b["low_us"],c["low_us"]),high_us=max(b["high_us"],c["high_us"]),
             slower_adj=int(strict>1),faster_adj=int(top<1),alarm=int(a["ratio"]>1.20),
             harm=int(lo>1.20),gain=int(hi<1/1.1),aa=max(abs(x["ratio"]-1) for x in noise if x["run"]),
             order_gap=max(abs(x["old_first_ratio"]-x["old_last_ratio"]) for x in (b,c)))
    for percent in MARGINS:
        eps=percent/100.
        z["within"+str(percent)]=int(lo>=1-eps and hi<=1+eps)
        z["within_adj"+str(percent)]=int(strict>=1-eps and top<=1+eps)
        z["noise_within"+str(percent)]=int(all(x["lower"]>=1-eps and x["upper"]<=1+eps
                                               for x in noise if x["run"]))
    return z


def cells(logs):
    parts=by(logs,("index","phase","clock","arm"))
    cases=grid()
    for (i,p,clock,k),xs in sorted(parts.items()):
        yield dict(**cases[i],phase=p,clock=clock,arm=k,**confirm(xs,parts[i,p,clock,"aa"]))


def overview(z):
    table={(q["index"],q["phase"],q["clock"],q["arm"]):q for q in z}
    for case in grid():
        i=case["index"]
        active=(("first","csr","wall","first"),("layer","csr","wall","layer"),("ptr_sites","csr","wall","ptr"),
                ("soft_sites","csr","wall","soft"),("all","csr","wall","new"),("event","csr","event","new"),
                ("original","csr","wall","stock"),("aa","csr","wall","aa"))
        r=dict(**case)
        if case["sample"]=="Cora":
            active+=(("coo","coo","wall","new"),("module","module","wall","new"),
                     ("index","index","replay","new"),("ptr","ptr","replay","new"))
        for title,phase,clock,k in active:
            x=table[i,phase,clock,k]
            r[title+"_valid"]=x["valid"]
            if x["valid"]:
                for key in ("old_us","ratio","delta","lower","upper","within1","within2","within5",
                            "adj_lo","adj_hi","slow","fast","within_adj2"):
                    r[title+"_"+key]=x[key]
        yield r


def main(root=RESULTS,dest=ROOT):
    checks,measured,trace=[],[],[]
    meta=builds(root)
    for r in range(3):
        measured.extend(parse(root/"gat"/f"cora-{r}.jsonl.gz",r,meta,checks,trace))
    assert len(trace)==3*188 and len(checks)==3*396
    results=list(cells(measured))
    assert len(results)==(7*16+3*4*2)*2+4*(2+3)
    layers=list(overview(results))
    for tag,rows in dict(trace=trace,checks=checks,runs=measured,cells=results,scopes=layers).items():
        write_csv(dest/f"gat_{tag}.csv",rows)
    print("Cora",len(layers),"settings",len(results),"comparisons",
          sum(not x["valid"] for x in results),"invalid")


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("--smoke",type=Path)
    args=p.parse_args()
    if args.smoke:
        preflight(args.smoke)
    else:
        main()
