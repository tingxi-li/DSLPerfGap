"""Partition each test-backend-ops runner time by recorded API calls."""
from hashlib import sha256
import math
from statistics import median

from .build import RESULTS
from .design import read
from .graph_report import ROOT,by
from .stats import data,write_csv
from .submit_build import MANIFEST,SPECIAL
from .submit_design import CASES,CAPS,HITS,cases,command,seed
from .topk_report import results

KEY="run j chosen n m k side cap seed order within".split()
TYPES={(0,0):"direct",(1,1):"capture",(0,1):"replay"}


def parse(item):
    assert item["returncode"]==0 and item["cmd"]==command(item)
    official,=results(item["stdout"])
    base={k:item[k] for k in KEY}
    assert all(official[k]==base[k] for k in ("n","m","k"))
    assert official["valid"] and official["test_mode"]=="perf"
    stamps=[]
    events=[]
    for line in item["stderr"].splitlines():
        if not line.startswith("MERGE "):
            continue
        v=line.split()
        if v[1]=="row":
            stamps.append(int(v[2]))
            continue
        assert v[1] in ("timed","extra")
        n,idx,b,p,t=map(int,v[2:])
        assert t>0 and 0<n<=base["cap"]
        events.append(dict(**base,loop=v[1],invocation=idx,repeat=n,begin=b,launch=p,
                           path=TYPES.get((b,p),"mixed"),elapsed=t,us=t/n))
    assert len(stamps)==item["m"],(len(stamps),item["m"])
    timed=[x for x in events if x["loop"]=="timed"]
    extra=[x for x in events if x["loop"]=="extra"]
    assert events==timed+extra and len(extra)==SPECIAL
    assert len({x["repeat"] for x in events})==1
    assert all([x["invocation"] for x in batch]==list(range(len(batch))) for batch in (timed,extra))
    elapsed=sum(t["elapsed"] for t in timed)
    count=sum(t["repeat"] for t in timed)
    assert elapsed-timed[-1]["elapsed"]<10**6<=elapsed
    assert count==int(official["n_runs"])
    assert abs(elapsed/count-float(official["time_us"]))<.00001
    summary=dict(**base,calls=len(timed),repeat=timed[0]["repeat"],total=count,timed=elapsed/count,
                 extra=sum(t["elapsed"] for t in extra)/sum(t["repeat"] for t in extra),
                 reused=int(all(t["path"]=="replay" for t in extra)),wall=item["wall"],
                 fingerprint=sha256(str(stamps).encode()).hexdigest())
    for path in ("direct","capture","replay","mixed"):
        subset=[q for q in timed if q["path"]==path]
        elapsed_path=sum(t["elapsed"] for t in subset)
        summary[path+"_calls"]=len(subset)
        summary[path+"_share"]=elapsed_path/elapsed
        summary[path+"_us"]=elapsed_path/sum(t["repeat"] for t in subset) if subset else None
        summary[path+"_per_call"]=elapsed_path/count
    return summary,events,stamps


def effect(x,y):
    for k in ("j","run","n","m","k","seed","repeat","cap","chosen","fingerprint"):
        assert x[k]==y[k]
    item={k:x[k] for k in ("j","run","n","m","k","cap","repeat","chosen")}
    for side,z in (("old",x),("new",y)):
        assert z["side"]==side
        for key in ("timed","extra","calls","reused","replay_share","direct_calls","capture_calls","replay_calls"):
            item[side+"_"+key]=z[key]
    item["valid"]=int(x["reused"] and y["reused"] and not x["mixed_calls"] and not y["mixed_calls"])
    item["ratio"]=y["timed"]/x["timed"]
    item["steady"]=y["extra"]/x["extra"]
    item["excess_old"]=x["timed"]-x["extra"]
    item["excess_new"]=y["timed"]-y["extra"]
    for p in ("direct","capture","replay","mixed"):
        item[p+"_contribution"]=y[p+"_per_call"]-x[p+"_per_call"]
    assert math.isclose(sum(v for k,v in item.items() if k.endswith("_contribution")),y["timed"]-x["timed"],abs_tol=1e-8)
    return item


def report(root=RESULTS,dest=ROOT):
    manifest={r["side"]:r for r in read(root/MANIFEST)}
    selected=[(int(x["n"]),int(x["m"]),int(x["k"])) for x in read(dest/"topk_native.csv")
              if x["mode"]=="stock" and float(x["ratio0"])>1.2]
    assert sorted(selected)==sorted(HITS)
    calls=[]
    submits=[]
    for r in range(3):
        t=data(root/"submit"/f"sub-{r}.jsonl.gz")
        assert t[0]["seed"]==seed(r) and t[1]["compiled"]==manifest and not t[1]["smoke"]
        assert t[-2]["kind"]=="complete"
        for x,expected in zip(t[2:-2],cases(r),strict=True):
            assert x["kind"]=="measurement" and all(x[k]==v for k,v in expected.items())
            row,trace,_=parse(x)
            calls.append(row)
            submits+=trace
    for _,rows in by(calls,("j","run")).items():
        assert len(rows)==4 and len({r["fingerprint"] for r in rows})==1
    paired=[]
    for _,group in sorted(by(calls,("j","run","cap")).items()):
        old,new=sorted(group,key=lambda x:x["side"],reverse=True)
        paired.append(effect(old,new))
    summary=[]
    for (i,cap),runs in sorted(by(paired,("j","cap")).items()):
        a,b,c=runs
        assert [z["run"] for z in runs]==[0,1,2]
        entry={k:a[k] for k in ("j","cap","repeat","chosen","n","m","k")}
        ok=all(x["valid"] for x in runs)
        entry["valid"]=int(ok)
        for name in ("ratio","steady","old_timed","new_timed","old_extra","new_extra","old_replay_share",
                     "new_replay_share","old_replay_calls","new_replay_calls","old_calls","new_calls",
                     "excess_old","excess_new"):
            entry[name]=median(x[name] for x in runs)
        for field in ("ratio","steady"):
            entry[field+"_harm"]=int(ok and all(x[field]>1.2 for x in runs))
            entry[field+"_gain"]=int(ok and all(x[field]<1/1.10 for x in runs))
            for r in runs:
                entry[field+str(r["run"])]=r[field]
        summary.append(entry)
    assert len(summary)==len(CASES)*len(CAPS)
    for name,items in (("calls",calls),("events",submits),("pairs",paired),("cases",summary)):
        write_csv(dest/f"submit_{name}.csv",items)
    return summary


if __name__=="__main__":
    print("Configurations",len(report()))
