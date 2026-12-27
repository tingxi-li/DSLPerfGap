"""Finite-sample robustness and how repetition affects pass-0 warnings."""
from argparse import ArgumentParser
from collections import defaultdict
from statistics import median

import numpy as np

from .analyze import THRESH,DEV,DEFAULT
from .build import RESULTS
from .design import read
from .stats import data,median_indices,write_csv

PREFIXES=(1,3,5,7,11,15,21,31)


def rank_cut():
    rank=np.quantile(median_indices(31),.025)
    assert rank==10
    return int(rank)


def one(values,cut,threshold=THRESH):
    """How many values have to cross before the order statistic can fail?"""
    assert len(values)==31
    count=sum(int(y>threshold) for y in values)
    need=31-cut
    out=dict(over=count,bad=31-count,erase_lower=max(0,count-need+1),
             erase_median=max(0,count-15),minimum_subset=2*(31-count)+1 if count>15 else None)
    chunks=[values[:10],values[10:20],values[20:]]
    out.update(worst_third=min(map(median,chunks)),best_third=max(map(median,chunks)))
    return out


def join(root,dest):
    table={(x["study"],int(x["id"]),int(x["index"])):x for x in read(dest/"pairs.csv")}
    cut=rank_cut()
    for pr in read(dest/"prs.csv"):
        if pr["primary"]!="1":
            continue
        study=pr["study"]
        p=int(pr["id"])
        durations=defaultdict(list)
        for j in range(3):
            for x in data(root/study/f"{p}-{j}.jsonl.gz"):
                if x["kind"]!="time":
                    continue
                assert x["run"]==j and x["valid"] and len(x["checks"])==10
                old,new=x["samples"]["old"],x["samples"]["new"]
                assert len(old)==len(new)==31
                values=[b/a for a,b in zip(old,new)]
                gaps=[b-a for a,b in zip(old,new)]
                c=table[study,p,x["index"]]
                assert median(values)==float(c["ratio"+str(j)])
                assert sorted(values)[cut]==float(c["lo"+str(j)])
                durations[x["index"]].append((values,gaps))
        assert len(durations)==int(pr["n"])
        for idx,runs in sorted(durations.items()):
            screen,u,v=runs
            first,second=(one(a[0],cut) for a in (u,v))
            t=table[study,p,idx]
            assert int(t["harmed"])==int(first["erase_lower"]>=1 and second["erase_lower"]>=1)
            item=dict(study=study,series=pr["series"],id=p,pr=int(pr["pr"]),index=idx,name=t["name"],
                      dev=int(t["dev"]),harm=int(t["harmed"]),pr_harm=int(pr["harm"]),
                      dev_gain_pairs=sum(d<=1/DEV for d in screen[0]),
                      above1=first["over"],above2=second["over"],
                      support=min(first["over"],second["over"]),
                      worst_third=min(first["worst_third"],second["worst_third"]),
                      erase_lower=min(first["erase_lower"],second["erase_lower"]),
                      erase_median=min(first["erase_median"],second["erase_median"]))
            item["dev_gain_pairs"]=item["dev_gain_pairs"] if item["dev"] else None
            if item["harm"]:
                item["guarantee"]=max(first["minimum_subset"],second["minimum_subset"])
            for n in PREFIXES:
                ratio=median(screen[0][:n])
                gap=median(screen[1][:n])
                item[f"n{n}"]=int(ratio>THRESH)
                item[f"us{n}"]=int(ratio>THRESH and gap>2)
            assert item["n31"]==int(t["alarm"])
            yield item


def prefix(points,name):
    cells=[x for x in points if not x["dev"]]
    if not cells:
        return
    groups=defaultdict(list)
    for c in cells:
        groups[c["study"],c["id"]].append(c)
    for n in PREFIXES:
        for absolute in (0,2):
            tag=("us" if absolute else "n")+str(n)
            fields=defaultdict(int)
            for q in groups.values():
                truth=any(x["harm"] for x in q)
                assert all(x["pr_harm"]==truth for x in q)
                alarm=any(x[tag] for x in q)
                fields["pr_harm"]+=truth
                fields["pr_flag"]+=alarm
                fields["pr_hit"]+=truth and alarm
                fields["pr_false"]+=alarm and not truth
                fields["pr_located"]+=any(x[tag] and x["harm"] for x in q)
            yield dict(subset=name,pairs=n,floor=absolute,prs=len(groups),held=len(cells),**fields,
                       confirmed=sum(x["harm"] for x in cells),alerts=sum(x[tag] for x in cells),
                       supported=sum(x["harm"]*x[tag] for x in cells),
                       unsupported=sum((1-x["harm"])*x[tag] for x in cells))


def main(dest):
    grid=list(join(RESULTS,dest))
    series=sorted({x["series"] for x in grid})
    subsets={s:[t for t in grid if t["series"]==s] for s in series}
    if "new" in subsets:
        subsets["released"]=[x for x in grid if x["study"]=="cohort"]
    rows=[v for k,points in subsets.items() for v in prefix(points,k)]
    if grid:
        write_csv(dest/"stability.csv",grid)
        write_csv(dest/"prefixes.csv",rows)
        print(len(grid),"cases",len(rows),"prefixes")


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("--replica",action="store_true")
    opts=p.parse_args()
    main(DEFAULT/"replication" if opts.replica else DEFAULT)
