"""Independent standard-library analysis of the historical TopK case and RPN timings.

Run with python3 -I -S. Classifications are made before reading the released
tables. Input grids and the recorded observations determine the denominators.
"""
from argparse import ArgumentParser
from collections import Counter,defaultdict
import csv
import gzip
import json
from math import comb,isclose,isfinite,prod
from pathlib import Path
from statistics import median,mean

HOME=Path(__file__).resolve().parent
ROOT=HOME/"results"
EDGES={60314:("old","aa","cap","new"),63431:("reverted","duplicate","cap2","before")}


def csv_data(path):
    with path.open(encoding="utf-8",newline="") as f:
        return list(csv.DictReader(f))


def logs(directory,n):
    paths=sorted((ROOT/directory).glob("*.jsonl.gz"))
    assert len(paths)==n
    for p in paths:
        with gzip.open(p,"rt") as f:
            rows=[json.loads(line) for line in f]
        assert rows[0]["kind"]=="env" and rows[-1]["kind"]=="done" and rows[-2]["kind"]=="complete"
        assert rows[1]["kind"]=="panel" and not rows[1]["smoke"]
        yield rows[1],rows[2:-2]


def valid(t,names,n):
    samples=t["samples"]
    assert t["inner"]==1 and set(samples)==set(names)
    assert all(len(x)==n and all(isfinite(v) and v>0 for v in x) for x in samples.values())
    assert len(t["order"])==n and all(sorted(x)==sorted(names) for x in t["order"])
    return samples


def exact(n,factor):
    k=0
    while sum(comb(n,i) for i in range(k+1))*factor*20<=2**n:
        k+=1
    return k


def endpoint(n):
    # Distribution of the resampled median rank for n independent draws.
    # With 31 blocks this yields ranks 11 and 21, also used by the frozen
    # finite bootstrap. Never treat different blocks as different models.
    for k in range(1,n+1):
        cdf=sum(comb(n,j)*k**j*(n-k)**(n-j) for j in range(n//2+1,n+1))
        if 40*cdf>=n**n:
            return k


def contrast(x,y):
    return (sorted(b/a for a,b in zip(x,y,strict=True)),
            sorted(b-a for a,b in zip(x,y,strict=True)))


def stable(x,y,model=False):
    a,b=contrast(x,y)
    return .99<median(a)<1.01 if model else 1/1.05<=median(a)<=1.05 or abs(median(b))<2


def decide(small,large,ok=True):
    if not ok:
        return "unstable"
    return "loss" if small>1.2 else "gain" if large<1/1.10 else "other"


def kernels():
    grid=csv_data(HOME/"bounds_grid.csv")
    assert len(grid)==372
    nodes={}
    for row in csv_data(ROOT/"bounds_machine.csv"):
        nodes[row["arm"],int(row["precision"]),int(row["dimension"]),int(row["width"])]=row["name"]
    assert len(nodes)==80
    names=sum(EDGES.values(),())
    launches=("prior","prior","prior","landed","reverted","reverted","reverted","before_revert")
    by_input=defaultdict(dict)
    hashes={}
    row_checks=0
    for meta,body in logs("bounds",12):
        r=meta["run"]
        active=None
        for t in body:
            i=t["index"]
            v=grid[i]
            assert t["part"]==meta["part"]==v["part"] and t["run"]==r
            if t["kind"]=="case":
                assert active is None
                active=i
                assert v=={k:str(q) for k,q in t["params"].items()}
                c=t["params"]
                sizes=list(map(int,v["shape"].split("x")))
                assert (c["m"],c["n"])==(prod(sizes[:-1]),sizes[-1])
                key=(r,c["count"],c["dtype"])
                digest=t["flat"]
                assert hashes.setdefault(key,digest)==digest
                verified=set()
            assert active==i
            if t["kind"]=="setup":
                for arm,src in zip(names,launches,strict=True):
                    seq=t["nodes"][arm]
                    assert len(seq)==1+c["ordered"]
                    kernel=nodes[src,c["dtype"],1 if c["m"]==1 else 2,0]
                    x,=[q for q in seq if q["kernel"]==kernel]
                    cap=1024 if arm in ("old","aa","reverted","duplicate") else 512
                    assert x["block"]==[min(32*((sizes[-1]+31)//32),cap),1,1]
                    assert x["grid"]==[min(65535,c["m"]),(c["m"]+65534)//65535,1]
            if t["kind"]=="check":
                assert t["same"] and not t["errors"] and set(t["details"])==set(names)
                for ops in t["details"].values():
                    assert all(ops[q] for q in ("ok","safe","bounds","distinct","lookup","values"))
                    assert not c["ordered"] or ops["ordered"]
                verified.add(t["stage"])
            if t["kind"]=="time":
                k=i,t["phase"]
                assert r not in by_input[k]
                by_input[k][r]=valid(t,names,31)
            if t["kind"]=="finish":
                assert digest==t["flat"] and verified=={"direct","graph","cold","repeat"}
                row_checks+=1
                active=None
        assert active is None
    assert row_checks==1116 and len(by_input)==744
    lo=endpoint(31)
    hi=exact(31,372*2*2*2*5*3)
    assert lo==11 and hi==3
    decisions={}
    tallies=Counter()
    for (i,phase),runs in by_input.items():
        assert set(runs)=={0,1,2}
        for pr,(old,aa,cap,new) in EDGES.items():
            good=all(stable(runs[j][old],runs[j][aa]) for j in (1,2))
            for label,after,base in (("total",new,(old,aa)),("launch",cap,(old,aa)),("declaration",new,(cap,))):
                estimates=[contrast(runs[j][o],runs[j][after]) for j in (1,2) for o in base]
                calc=mean(median(contrast(runs[j][base[0]],runs[j][after])[0]) for j in (1,2))
                answers={}
                for k,name,micro in ((lo,"label","loss2us"),(hi,"strict","strict2us")):
                    state=decide(min(a[k-1] for a,b in estimates),max(a[-k] for a,b in estimates),good)
                    answers[name]=state
                    answers[micro]=str(int(state=="loss" and min(b[k-1] for a,b in estimates)>2))
                decisions[i,phase,pr,label]=answers,calc
                if phase=="cold" and label=="total":
                    v=grid[i]
                    if v["match"]=="1":
                        tallies[pr,"field",answers["label"]]+=1
                    if v["source"]=="60314" and v["dtype"]=="32" and v["ordered"]=="1":
                        tallies[pr,"initial",answers["label"]]+=1
    assert len(decisions)==4464
    for row in csv_data(ROOT/"tables/bounds_summary.csv"):
        match,ratio=decisions.pop((int(row["index"]),row["phase"],int(row["edge"]),row["contrast"]))
        assert all(row[k]==v for k,v in match.items()) and isclose(float(row["ratio"]),ratio,rel_tol=1e-12)
    assert not decisions
    print("372 inputs, both schedules and source pairs, 4,464 decisions reproduced")
    for name in ("initial","field"):
        print(name,{(p,s):n for (p,k,s),n in sorted(tallies.items()) if k==name})


def reservations():
    grid=csv_data(HOME/"residency_grid.csv")
    assert len(grid)==288
    # numerator, denominator and duplicate of that denominator
    contrasts={"total":("new","old","aa"),"launch":("cap","old","aa"),
               "declaration":("new","cap","copy"),"restrict":("three","four","twin"),
               "below":("minus","four","twin"),"placebo":("high","low","replica"),
               "before":("low","four","twin"),"after":("high","three","pair")}
    names={a for tup in contrasts.values() for a in tup}
    inputs=defaultdict(dict)
    for h,body in logs("residency",12):
        g=h["group"]
        r=h["run"]
        dev=h["device"]
        assert dev["sm"]==108 and dev["registers"]==65536 and dev["max_threads"]==2048
        d=h["cutoff"]
        assert h["meta"]["active"]==4 and h["meta"]["dynamic"]==d>1
        space={"minus":d-1,"four":d,"twin":d,"three":d+1,"pair":d+1,"low":d,"high":d+1,"replica":d}
        assert len(body)==72*8
        for p in range(72):
            a,b,c,u,v,w,x,y=body[p*8:p*8+8]
            idx=a["index"]
            q=a["params"]
            assert all((t["index"],t["group"],t["run"],t["pos"])==(idx,g,r,p) for t in (a,b,c,u,v,w,x,y))
            assert a["kind"]=="case" and {k:str(z) for k,z in q.items()}==grid[idx]
            m=q["m"]
            assert q["extra"]==int((m+323)//324>(m+431)//432)
            assert b["kind"]=="setup" and y["kind"]=="finish" and a["flat"]==y["flat"]
            assert set(b["description"])==names==set(b["nodes"])
            for arm,z in b["description"].items():
                new=arm in ("new","low","high","replica")
                count=1024 if arm in ("old","aa") else 512
                size=space.get(arm,0)
                assert z["identical"] and z["threads"]==count and z["dynamic"]==size
                assert z["registers"]==(40 if new else 32)
                assert z["active"]==(2 if count==1024 else 3 if new or size>d else 4)
                seq=b["nodes"][arm]
                assert len(seq)==1+q["ordered"]
                pick,=[t for t in seq if "gatherTopK" in t["kernel"]]
                assert pick["block"]==[count,1,1] and pick["grid"]==[m,1,1] and pick["shared"]==size
            for t,j in ((c,"first"),(v,u["phase"]),(x,w["phase"])):
                assert t["kind"]=="valid" and t["phase"]==j
                assert set(t["details"])==set(t["equal"])==names and all(t["equal"].values())
                for result in t["details"].values():
                    assert all(result[k] for k in ("ok","safe","values","bounds","distinct","lookup"))
                    assert not q["ordered"] or result["ordered"]
            assert {u["phase"],w["phase"]}=={"cold","repeat"}
            for t in u,w:
                key=idx,t["phase"]
                assert t["kind"]=="time" and r not in inputs[key]
                inputs[key][r]=valid(t,names,31)
    assert len(inputs)==576
    ordinary,adjusted=endpoint(31),exact(31,288*2*2*8*2*3)
    assert (ordinary,adjusted)==(11,3)
    decisions={}
    for (i,phase),runs in inputs.items():
        assert set(runs)=={0,1,2}
        for title,(op,old,dup) in contrasts.items():
            good=all(stable(runs[r][old],runs[r][dup]) for r in (1,2))
            stats=[contrast(runs[r][base],runs[r][op]) for r in (1,2) for base in (old,dup)]
            calc=dict(ratio=mean(median(t) for t,_ in stats[::2]),
                      delta=mean(median(t) for _,t in stats[::2]))
            labels={}
            for k,name,lower,upper,delta in ((ordinary,"label","lo","hi","delta_lo"),
                                           (adjusted,"strict","lower","upper","floor")):
                small=calc[lower]=min(x[k-1] for x,_ in stats)
                large=calc[upper]=max(x[-k] for x,_ in stats)
                calc[delta]=min(y[k-1] for _,y in stats)
                code=decide(small,large,good)
                if code=="other":
                    code="bounded" if .95<small and large<1.05 else "unresolved"
                labels[name]=code
            decisions[i,phase,title]=calc,labels
    n=len(decisions)
    assert n==4608
    for t in csv_data(ROOT/"tables/residency_cases.csv"):
        numbers,labels=decisions.pop((int(t["index"]),t["phase"],t["contrast"]))
        assert all(t[k]==v for k,v in labels.items())
        assert all(isclose(float(t[k]),v,rel_tol=1e-12,abs_tol=1e-12) for k,v in numbers.items())
    assert not decisions
    print("288 fixed-binary workloads, 13 arms and",n,"contrasts reproduced")


def detector_cases():
    counts={"faster":5,"mobile":3,"mask":5}
    expected=defaultdict(dict)
    calls=0
    images=0
    ids=defaultdict(set)
    for desc,log in logs("proposals",18):
        model,dt,r=(desc[t] for t in ("model","mode","run"))
        n=counts[model]
        positions=defaultdict(list)
        for t in log:
            positions[t["pos"]].append(t)
        assert len(positions)==36
        for pos,block in positions.items():
            images+=1
            calls+=n
            first,obs=block[:2]
            slot=first["slot"]
            cfg=first["setting"]
            assert first["kind"]=="request" and obs["kind"]=="inventory"
            assert len(obs["levels"])==n and first["asset"]["role"]=="measurement"
            assert slot%3==r and slot>=3
            ids[model,dt,cfg,r].add(first["asset"]["image_id"])
            assert all(t["setting"]==cfg and t["slot"]==slot and t["run"]==r for t in block)
            assert obs["image"]==block[-1]["image"] and obs["scores"]==block[-1]["scores"]
            levels={t["level"]:t for t in block if t["kind"]=="level"}
            assert len(levels)==n
            for j,l in levels.items():
                c=l["params"]
                assert c==obs["levels"][j] and c["k"]==min(c["n"],first["cap"])
                assert l["equal"]["old"] and l["equal"]["aa"]
                assert all(l["equal"][a]==(z==l["keys"]["old"]) for a,z in l["keys"].items())
            chosen,=[t for t in block if t["kind"]=="selector"]
            global_ok=chosen["equal"]
            before,after=[t for t in block if t["kind"]=="predictions"]
            assert before["checks"]==after["checks"] and before["parent"]==after["parent"]
            exact={a:v["same"] for a,v in before["checks"].items()}
            assert exact["old"] and exact["aa"] and all(v["indices"] for v in after["checks"].values())
            assert global_ok["aa"]
            assert sum(q["kind"]=="time" for q in block)==2*n+3
            for t in block:
                if t["kind"]=="selected":
                    assert all(t["valid"].values())
                if t["kind"]=="isolated":
                    assert all(t["correct"].values())
                if t["kind"]!="time":
                    continue
                scope=t.get("scope","detector")
                level=int(scope[5:]) if scope.startswith("level") else -1
                if level>=0:
                    scope="level"
                full=scope=="detector"
                phases="wall" if full else t["phase"]
                arms=("old","aa","new","cap")+(("native","first","rest") if level<0 else ())
                samples=valid(t,arms,11 if full else 31)
                valid_arms=levels[level]["equal"] if level>=0 else global_ok
                for a in arms:
                    if a in ("old","aa"):
                        continue
                    for base in (("old","cap") if a=="new" else ("old",)):
                        key=(model,dt,cfg,scope,phases,level,a,base)
                        allowed=all(valid_arms[token] and (exact[token] or not full) for token in (a,base))
                        ratios=[median(contrast(samples[k],samples[a])[0])
                                for k in (("old","aa") if base=="old" else (base,))]
                        ref,d=contrast(samples["old"],samples["aa"])
                        assert (r,slot) not in expected[key]
                        expected[key][r,slot]=ratios,median(ref),median(d),allowed
    assert len(ids)==54 and all(len(q)==12 for q in ids.values())
    assert (images,calls)==(648,2808)
    return expected


def detector():
    raw=detector_cases()
    computed={}
    rank=exact(12,2)
    assert rank==3
    tallies=Counter()
    for key,inputs in raw.items():
        model,dt,setting,scope,prep,level,arm,base=key
        assert len(inputs)==36
        model_time=scope=="detector"
        ok=True
        lower=[]
        upper=[]
        estimates=[]
        for r in (1,2):
            pairs=[v for (j,slot),v in inputs.items() if j==r]
            assert len(pairs)==12
            drift=median(q[1] for q in pairs)
            gap=median(q[2] for q in pairs)
            ok &= (.99<drift<1.01) if model_time else (1/1.05<=drift<=1.05 or abs(gap)<2)
            for values in zip(*(p[0] for p in pairs),strict=True):
                ordered=sorted(values)
                lower.append(ordered[rank-1])
                upper.append(ordered[-rank])
            estimates.append(median(q[0][0] for q in pairs))
        matches=sum(v[-1] for v in inputs.values())
        low,high=min(lower),max(upper)
        labels={}
        for m in (1,2,5):
            h,l=(1+m*.01,1-m*.01) if model_time else (1.20,1/1.10)
            val=("invalid" if matches<36 else "unstable" if not ok else "loss" if low>h else "gain" if high<l
                 else "bounded" if l<low and high<h else "unresolved")
            labels["decision"+str(m)]=val
            if arm=="new" and base=="old" and m==1:
                tallies[scope,prep,val]+=1
        computed[key]=labels,mean(estimates),matches
    count=len(computed)
    for t in csv_data(ROOT/"tables/proposals_summary.csv"):
        key=t["model"],t["mode"],t["setting"],t["scope"],t["phase"],int(t["level"]),t["arm"],t["base"]
        decisions,ratio,valid_rows=computed.pop(key)
        assert isclose(float(t["ratio"]),ratio,rel_tol=1e-12)
        assert int(t["matched"])==valid_rows and all(t[k]==v for k,v in decisions.items())
    assert not computed
    print(f"648 detector requests, 2,808 TopK sites, {count} decisions reproduced")
    print({k:v for k,v in sorted(tallies.items())})


if __name__=="__main__":
    if not __debug__:
        raise SystemExit("Run without -O to enable the checks.")
    p=ArgumentParser(description=__doc__)
    p.add_argument("--operators",action="store_true",help="Only the standalone workload study")
    a=p.parse_args()
    kernels()
    if not a.operators:
        reservations()
        detector()
