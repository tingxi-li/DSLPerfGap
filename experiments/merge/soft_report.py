"""K3a. Distinguish kernel-body effects, launch geometry and conditional routes."""
from argparse import ArgumentParser
from pathlib import Path
from statistics import median

from .build import RESULTS
from .graph_report import ROOT,by
from .soft_check import FIRST,NEXT,ARMS,PAIRS,PHASES,SECTIONS,digest,grid,manifest,parse,preflight
from .stats import write_csv


def combine(measurements):
    items=by(measurements,("pr","index","phase","before","after"))
    for p in ARMS:
        for q in grid(p):
            for phase in PHASES:
                for u,v in PAIRS[p]:
                    part=items.pop((p,q["index"],phase,u,v))
                    a,b,c=sorted(part,key=lambda t:t["run"])
                    assert [x["run"] for x in (a,b,c)]==[0,1,2]
                    base={k:q[k] for k in ("pr","index","stage","m","n","dtype","xoff")}
                    z=dict(**base,phase=phase,before=u,after=v,valid=int(all(t["valid"] for t in part)),
                           source=q[u],target=q[v],same_route=int(q[u].split("/")[0]==q[v].split("/")[0]))
                    if z["valid"]:
                        lower=min(b["lo"],c["lo"])
                        upper=max(b["hi"],c["hi"])
                        low=min(b["simultaneous_lo"],c["simultaneous_lo"])
                        high=max(b["simultaneous_hi"],c["simultaneous_hi"])
                        stable=min(b["stable"],c["stable"])
                        floor=min(b["delta_lo"],c["delta_lo"])
                        z.update(lower=lower,upper=upper,delta_lower=floor,sim_lo=low,sim_hi=high,stable=stable,
                                 harmed=int(lower>1.20),safe=int(upper<=1.20),gain=int(upper<1/1.10),
                                 robust=int(stable and low>1.20 and floor>2),
                                 aa=max(abs(h["aa"]-1) for h in (b,c)))
                        for k in ("old_us","new_us","ratio","delta"):
                            z[k]=median(x[k] for x in (a,b,c))
                            for t in (a,b,c):
                                z[k+str(t["run"])]=t[k]
                    yield z
    assert not items


def effects(cells):
    for (p,i,phase),g in sorted(by(cells,("pr","index","phase")).items()):
        index={(q["before"],q["after"]):q for q in g}
        assert set(index)==set(PAIRS[p]) and len(index)==len(g)
        base=index["old","new"]
        terms=("small","small_generic") if p==FIRST else ("warp1024","no_reg","both")
        for arm in terms:
            fixed=index["old",arm]
            changed=index["new",arm]
            assert base["valid"]==fixed["valid"]==changed["valid"]
            z={k:base[k] for k in ("pr","index","stage","m","n","dtype","xoff","phase","valid")}
            z.update(arm=arm,old=base["source"],new=base["target"],variant=fixed["target"],
                     same_path=changed["same_route"])
            if z["valid"]:
                z.update(plain=base["ratio"],plain_delta=base["delta"],ratio=fixed["ratio"],
                         saved_us=-changed["delta"],harmed=base["harmed"],robust=base["robust"],
                         residue=fixed["harmed"],faster=changed["gain"],
                         rescued=int(base["harmed"] and fixed["safe"]),
                         inconclusive=int(base["harmed"] and not fixed["safe"] and not fixed["harmed"]),
                         strong=int(base["robust"] and fixed["sim_hi"]<=1.20 and changed["sim_hi"]<1/1.10),
                         penalty=int(base["gain"] and fixed["harmed"]))
                if p==FIRST:
                    wide=index["old","wide"]
                    z.update(wide=wide["ratio"],sufficient=wide["harmed"],sufficient_robust=wide["robust"],
                             switch=int(changed["same_route"]==0),
                             both=int(wide["harmed"] and z["rescued"] and z["same_path"]))
            yield z


def summary(changes):
    for key,rows in sorted(by(changes,("pr","phase","arm")).items()):
        for label in ("all","sweep","rows","offset"):
            group=[v for v in rows if label=="all" or v["stage"]==label]
            valid=[x for x in group if x["valid"]]
            sel=[x for x in valid if x["harmed"]]
            for x in sel:
                assert x["rescued"]+x["inconclusive"]+x["residue"]==1
            out=dict(pr=key[0],phase=key[1],arm=key[2],subset=label,n=len(group),valid=len(valid),
                     harmed=len(sel),robust=sum(x["robust"] for x in sel),
                     rescued=sum(x["rescued"] for x in sel),strong=sum(x["strong"] for x in sel),
                     clear=sum(x["faster"] for x in sel),unresolved=sum(x["inconclusive"] for x in sel),
                     remains=sum(x["residue"] for x in sel),
                     penalty=sum(x["penalty"] for x in valid))
            if key[0]==FIRST:
                out.update(sufficient=sum(x["sufficient"] for x in sel),
                           same_removed=sum(x["same_path"] and x["rescued"] for x in sel),
                           same_both=sum(x["both"] for x in sel))
            yield out


def main(root=RESULTS,dest=ROOT):
    libs=manifest(root)
    sections=digest((root/SECTIONS).read_bytes())
    records,checks,nodes,measured=[],[],[],[]
    for p in ARMS:
        for r in range(3):
            measured.extend(parse(root/"soft"/f"{p}-{r}.jsonl.gz",p,r,libs,sections,records,checks,nodes))
    assert len(records)==260*3 and len(measured)==3*len(PHASES)*sum(len(grid(p))*len(PAIRS[p]) for p in ARMS)
    for group in by(records,("m","n","dtype","run")).values():
        assert len({v["source"] for v in group})==1
    cells=list(combine(measured))
    changes=list(effects(cells))
    counts=list(summary(changes))
    for tag,t in dict(records=records,nodes=nodes,checks=checks,runs=measured,cells=cells,
                      effects=changes,summary=counts).items():
        write_csv(dest/f"soft_{tag}.csv",t)
    print("Softmax interventions",len(cells),len(changes))
    for row in counts:
        if row["phase"]=="evict" and row["subset"]=="all":
            print(row)


if __name__=="__main__":
    parser=ArgumentParser()
    parser.add_argument("--smoke",type=Path)
    parser.add_argument("--only",type=int,nargs="+")
    args=parser.parse_args()
    if args.smoke:
        preflight(args.smoke,args.only or tuple(ARMS))
    else:
        main()
