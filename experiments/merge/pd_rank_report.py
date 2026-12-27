"""Read back every TopK rank result without GPU access."""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
from statistics import median,mean

from .bias_check import check_time
from .build import RESULTS
from .framework_check import validate_manifest
from .graph_report import ROOT,by
from .pd_rank_build import FIX,manifest
from .pd_rank_design import CASES,PREP,ORDERS,confirm,schedule,seed,settings,values
from .stats import data,lower_rank,write_csv
from .topk_switch_report import stable,precise

FAMILY=69*2*2*2*5
RANK=lower_rank(31,FAMILY)
assert RANK==5


def checked(t,stage):
    assert t["stage"]==stage and set(t["details"])==set(ORDERS)
    for x in t["details"].values():
        assert set(x)=={"scores","ids","untouched"}
    valid=t["safe"] and all(all(v.values()) for v in t["details"].values())
    assert valid==t["valid"]
    return valid


def job(r,folder,root=RESULTS):
    raw=data(folder/f"{FIX}-{r}.jsonl.gz")
    env,h=raw[:2]
    assert env["seed"]==seed(r) and h["kind"]=="panel"
    assert h["pr"]==FIX and h["run"]==r and h["smoke"]==(r==3)
    assert h["builds"]==validate_manifest(root) and h["fix"]==manifest(root)
    assert raw[-2]["kind"]=="complete" and raw[-2]["count"]==69
    stream=iter(raw[2:-2])
    failures=[]
    for pos,c in enumerate(schedule(r)):
        def take(kind):
            t=next(stream)
            assert t["kind"]==kind and t["run"]==r and t["pr"]==FIX
            assert t["index"]==c["index"] and t["pos"]==pos
            return t
        t=take("case")
        assert t["params"]==c
        hashes=values(c["n"],c["k"],r)[2]
        assert t["hashes"]==hashes
        valid=checked(take("check"),"direct")
        setup=take("setup")
        signatures=confirm(c,setup["nodes"])
        assert setup["signatures"]==signatures and setup["same_address"]
        valid=checked(take("check"),"captured") and valid
        results={}
        if valid and r!=3:
            for _ in PREP:
                row=take("time")
                phase=row["phase"]
                assert phase not in results
                q=check_time(row,["rank_"+v for v in ORDERS],phase,PREP[phase],1,31)
                results[phase]={v:q["rank_"+v] for v in ORDERS}
                valid=checked(take("check"),phase) and valid
        end=take("finish")
        assert end["valid"]==valid
        if not valid:
            failures.append(c["index"])
        yield dict(**c,run=r,pos=pos,valid=int(valid),**hashes,matrix=signatures["old"],
                   vector=signatures["new"],elapsed=end["elapsed"]),results if valid else {}
    assert not list(stream) and raw[-2]["failures"]==failures


def block(c,phase,q):
    ok=stable(q["aa"],q["old"])
    for key,(arm,refs) in CASES.items():
        for a in refs:
            x=sorted(map(float,precise(q[arm],q[a])))
            d=sorted(v-w for v,w in zip(q[arm],q[a]))
            yield dict(index=c["index"],run=c["run"],phase=phase,comparison=key,reference=a,aa=ok,
                       ratio=x[15],lo=x[10],hi=x[20],lower=x[RANK-1],upper=x[-RANK],
                       delta=d[15],old_us=median(q[a]),new_us=median(q[arm]))


def label(lo,hi,stable):
    if not stable:
        return "unstable"
    if lo>1.2:
        return "slower"
    if hi<1/1.10:
        return "faster"
    if 1/1.10<lo and hi<1.10:
        return "bounded"
    return "unresolved"


def effects(meta,obs):
    histories=by(meta,("index",))
    pool=by(obs,("index","phase","comparison"))
    for c in settings():
        i=c["index"]
        logs=histories[i,]
        assert len(logs)==3 and len({z["x"] for z in logs})==3
        assert len({(z["matrix"],z["vector"]) for z in logs})==1
        valid=int(all(t["valid"] for t in logs))
        for mode in PREP:
            for key,(arm,refs) in CASES.items():
                base=dict(**c,phase=mode,comparison=key,valid=valid)
                if not valid:
                    yield dict(**base,label="invalid",strict="invalid")
                    continue
                z=pool[i,mode,key]
                v={(t["run"],t["reference"]):t for t in z}
                assert len(v)==len(z)==3*len(refs)
                held=[v[r,a] for r in (1,2) for a in refs]
                aa=int(all(t["aa"] for t in held))
                primary=[v[r,refs[0]] for r in (1,2)]
                u={k:(min if k in ("lo","lower") else max)(t[k] for t in held) for k in ("lo","hi","lower","upper")}
                points={k:mean(t[k] for t in primary) for k in ("ratio","old_us","new_us","delta")}
                out=label(u["lo"],u["hi"],aa)
                strict=label(u["lower"],u["upper"],aa)
                assert strict in ("unresolved",out)
                yield dict(**base,stable=aa,ratio0=v[0,refs[0]]["ratio"],label=out,strict=strict,**points,**u)


def totals(rows):
    for key,group in sorted(by(rows,("phase","comparison")).items()):
        for topic in ("all","held","vector","matrix","vocab"):
            x=[r for r in group if topic=="all" or r["topic"]==topic]
            bins={}
            for p,f in (("","label"),("strict_","strict")):
                labels=Counter(t[f] for t in x)
                bins.update({p+m:labels[m] for m in ("invalid","unstable","faster","slower","bounded","unresolved")})
            yield dict(phase=key[0],comparison=key[1],subset=topic,cases=len(x),**bins)


def main(root=RESULTS,dest=ROOT):
    logs,obs=[],[]
    for r in range(3):
        for c,times in job(r,root/"pd_rank",root):
            logs.append(c)
            for phase,q in times.items():
                obs.extend(block(c,phase,q))
    cells=list(effects(logs,obs))
    assert len(logs)==207 and len(cells)==414
    for key,rows in dict(checks=logs,runs=obs,cases=cells,totals=list(totals(cells))).items():
        write_csv(dest/f"pd_rank_{key}.csv",rows)
    print(Counter(x["label"] for x in cells if x["comparison"]=="vector"))


if __name__=="__main__":
    parser=ArgumentParser()
    parser.add_argument("--folder",type=Path)
    parser.add_argument("--run",default=3,type=int)
    args=parser.parse_args()
    if args.folder:
        out=[t["valid"] for t,u in job(args.run,args.folder)]
        print("valid",sum(out),"of",len(out))
        assert sum(out)==len(out)==69
    else:
        main()
