"""Independent checks of matched nine-input sets, raw decisions and budget arithmetic.

Run from an extracted evidence directory with Python 3.12 and no third-party modules.
The historical inventory and public gates are inputs to this audit. The full verifier
also regenerates them. Uniform testing uses hypergeometric identities rather than
enumerating the 504 possible three-test orders.
"""
from collections import Counter,defaultdict
import csv
from fractions import Fraction as F
import gzip
from hashlib import sha256
import json
from math import comb, isclose
from pathlib import Path
from random import Random
from statistics import median

HERE=Path(__file__).resolve().parent
RAW=HERE/"results"
TABLES=RAW/"tables"
NAMES=("lower","power","upper")
RULES=(*NAMES,"minimum","maximum","extremes","path","symmetric","uniform")
MEASURES=("eligible","coverage","alarm","located","unsupported","unconfirmed","miss","tests","seconds")
TERMS=("loss","joint_loss","plus2")


def read(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def rows(name):
    return read(TABLES/("triplets_"+name+".csv"))


def close(a,b):
    assert isclose(float(a),float(b),rel_tol=1e-11,abs_tol=1.e-12),(a,b)


def encode(x):
    return json.dumps(x,sort_keys=True,separators=(",",":"))


def check_value(x,origin):
    before=json.loads(origin["params"])
    z=x["axis"]
    n=int(x["value"])
    assert int(x["original"])==json.loads(origin["axes"])[z] and n<int(x["original"])
    p=int(x["pr"])
    if z[0] in "dr" and z[1:].isdigit():
        j=int(z[1:])
        if isinstance(before["shape"],str):
            dims=before["shape"].split("x")
            dims[j]=str(n)
            before["shape"]="x".join(dims)
        else:
            if z.startswith("d"):
                before["shape"][j]=n
            else:
                assert p==11053
                before["extra"][0][j]=n
            order=before["extra"][0]
            if p==11053:
                before["out"]=[i*k for i,k in zip(before["shape"],order,strict=True)]
            else:
                before["out"]=[before["shape"][i] for i in order]
    else:
        assert before[z]==int(x["original"])
        before[z]=n
    assert json.loads(x["params"])==before,(p,x["index"])


def design_check():
    legacy={(t["pr"],t["params"]) for t in rows("known")}
    origins={(x["pr"],x["origin"]):x for x in read(HERE/"triplets_origins.csv")}
    ledger=read(HERE/"triplets_candidates.csv")
    selected={(t["pr"],t["id"]):t for t in ledger if t["status"]=="included"}
    frozen=read(HERE/"triplets_grid.csv")
    assert len(origins)==187 and len(selected)==315 and len(frozen)==2835
    assert len(set((x["pr"],x["params"]) for x in frozen))==len(frozen)
    assert sum(int(t["reused"]) for t in frozen)==329
    names=defaultdict(set)
    for (p,i),v in origins.items():
        names[p].add(v["stratum"])
        assert (p,v["params"]) in legacy
    for t in read(HERE/"neighbors_grid.csv")+read(HERE/"light_grid.csv"):
        if t["pr"]!="1846":
            assert (t["pr"],t["params"]) in legacy
    by_pr=defaultdict(dict)
    groups=defaultdict(list)
    for x in frozen:
        p=x["pr"]
        assert int(x["reused"])==((p,x["params"]) in legacy)
        check_value(x,origins[p,x["origin"]])
        by_pr[p][int(x["index"])]=x
        groups[p,x["id"]].append(x)
    assert set(selected)==set(groups)
    for (p,j),g in groups.items():
        g.sort(key=lambda z:int(z["value"]))
        item=selected[p,j]
        assert all(v["set"]==item["selected"] and all(v[k]==item[k] for k in
                   ("origin","axis","original","b","panel")) for v in g)
        b=int(item["b"])
        assert b>=16 and (b&(b-1))==0
        assert [int(v["value"]) for v in g]==[h*b//4+t for h in (3,4,5) for t in (-1,0,1)]
        count=sum(int(v["reused"]) for v in g)
        assert int(item["reused"])==count
        assert all(v["domain"]==("overlap" if count else "fresh") for v in g)
        for i,v in enumerate(g):
            assert (int(v["slot"]),int(v["step"]),v["center"])==(i,i%3-1,NAMES[i//3])
        up=sorted(range(9),key=lambda i:(int(g[i]["size"]),i))
        alt=[up[ix] for ix in (0,8,1,7,2,6,3,5,4)]
        seen=names[p].copy()
        new=[]
        for i in alt:
            k=g[i]["stratum"]
            if k not in seen:
                new.append(i)
                seen.add(k)
        expected=dict(lower=[1,2,0],power=[4,5,3],upper=[7,8,6],minimum=up[:3],maximum=up[::-1][:3],
                      extremes=alt[:3],path=(new+[i for i in alt if i not in new])[:3])
        for name,order in expected.items():
            assert all(v[name]==(str(order.index(i)+1) if i in order else "") for i,v in enumerate(g))
    counts=Counter((p,seq[0]["domain"]) for (p,j),seq in groups.items())
    assert len(by_pr)==22 and set(by_pr)-{p for p,d in counts if d=="fresh"}=={"1853"}
    assert sum(v for (p,d),v in counts.items() if d=="fresh")==156 and max(counts.values())==8
    assert len(counts)==43
    for meta in read(HERE/"triplets_frame.csv"):
        p=meta["pr"]
        assert int(meta["fresh_sets"])==counts[p,"fresh"] and int(meta["overlap_sets"])==counts[p,"overlap"]
        assert int(meta["inputs"])==len(by_pr[p])
    return by_pr


def paired(a,b):
    pairs=list(zip(a,b,strict=True))
    assert len(pairs)==31 and min(a+b)>0
    ratio=sorted(y/x for x,y in pairs)
    diff=sorted(y-x for x,y in pairs)
    out=dict(ratio=ratio[15],delta=diff[15],before=median(a),after=median(b))
    for name,j in (("lo",10),("hi",20),("low",2),("high",28)):
        out[name]=ratio[j]
        out["d"+name]=diff[j]
    return out


def signature(seq,n):
    parts=[]
    for x in seq:
        if x["kind"]!=0:
            parts.append(str(x["kind"]))
        else:
            assert x["kernel"] and not x["status"]
            parts.append(encode([x[k] for k in ("kernel","block","shared","grid")[:n]]))
    return sha256(encode(sorted(parts)).encode()).hexdigest()


def archives(p,grid,r,run):
    path=(HERE/"attempts/triplets_preflight" if r==3 else RAW/"triplets")/f"{p}-{r}.jsonl.gz"
    with gzip.open(path,"rt") as f:
        env,plan,*body,last,end=[json.loads(s) for s in f]
    assert env["kind"]=="env" and last["kind"]=="complete" and end["kind"]=="done"
    seed=12594247+int(p)*100000+10009*r
    assert env["seed"]==seed and plan["input_seed"]==int(p)*100000+10000*r+8617
    for k,h in env["digest"].items():
        allowed=(HERE/k,HERE.parent/"pilot"/k,*(HERE/"provenance").glob("*/"+k))
        assert any(v.is_file() and sha256(v.read_bytes()).hexdigest()==h for v in allowed),k
    assert all(t["hw"]["other"]==0 for t in [env,*body,last,end] if "hw" in t)
    assert (str(plan["pr"]),plan["run"],plan["smoke"])==(p,r,r==3)
    mode="direct" if p=="10441" else "graph"
    assert plan["phase"]==mode and len(grid)==last["count"]==plan["n"]
    order=list(range(len(grid)))
    Random(seed).shuffle(order)
    assert plan["indices"]==order
    segments=defaultdict(list)
    for t in body:
        assert t["pr"]==int(p) and t["run"]==r and t["index"]==order[t["pos"]]
        segments[t["index"]].append(t)
    assert list(segments)==order
    points={}
    failed=[]
    for i,s in segments.items():
        t=grid[i]
        assert s[0]["kind"]=="open_input" and s[-1]["kind"]=="close_input"
        args=json.loads(s[0]["q"])
        assert args["index"]==i and args["pr"]==int(p)
        if t["panel"]=="light":
            assert args["params"]==t["params"]
        else:
            assert all(args[k]==v for k,v in json.loads(t["params"]).items())
        checks=[z for z in s if z["kind"] in ("check","reference","finish","invalid")]
        valid=s[-1]["ok"]
        assert checks and valid==all(q.get("valid",False) for q in checks)
        timers=[q for q in s if q["kind"]=="time"]
        if r==3: assert not timers and valid
        if not valid: failed.append(i)
        rec=dict(cost=s[-1]["cost"],valid=valid)
        if r<3:
            a=run.pop((p,i,r))
            close(a["cost"],rec["cost"])
            assert int(a["valid"])==valid and a["phase"]==mode
        if valid:
            live=[v for v in checks if v["kind"]=="check"]
            expected=6 if t["panel"]=="light" else 2 if r==3 and plan["frame"] in ("J","FW") else 4
            assert len(live)==expected and all(z["intact"] and z.get("guards",True) for z in live)
            if r<3:
                nodes,=[z["nodes"] for z in s if z["kind"]=="setup"]
                assert signature(nodes["aa"],4)==signature(nodes["old"],4)
                for who in ("new","old"):
                    for key,z in (("names",1),("block",3),("grid",4)):
                        item=who+"_"+key
                        rec[item]=signature(nodes[who],z)
                        assert rec[item]==a[item]
                u,=[z for z in timers if z["phase"]==mode]
                assert u["prep"]=="evict" and u["inner"]==1 and u.get("pack",1)==1
                assert len(u["order"])==31 and all(sorted(v)==sorted(u["samples"]) for v in u["order"])
                values={k:[F(str(x)) for x in v] for k,v in u["samples"].items()}
                ctrl=paired(values["old"],values["aa"])
                rec["steady"]=F(20,21)<=ctrl["ratio"]<=F(21,20) or abs(ctrl["delta"])<2
                assert int(a["aa_ok"])==rec["steady"]
                close(a["control_ratio"],ctrl["ratio"])
                close(a["control_delta"],ctrl["delta"])
                for ref in ("old","aa"):
                    rec[ref]=paired(values[ref],values["new"])
                    for k,v in rec[ref].items(): close(a[ref+"_"+k],v)
        points[i]=rec
    assert failed==last["failures"]
    return points

def verify_cell(entry,point,gate):
    assert int(entry["admit"])==gate
    valid=all(t["valid"] for t in point)
    confirmed=valid and all(t["steady"] for t in point[1:])
    assert int(entry["valid"])==valid and int(entry["stable"])==confirmed
    alarm=point[0]["valid"] and point[0]["old"]["ratio"]>F(6,5)
    assert int(entry["alarm"])==alarm
    close(entry["cost"],point[0]["cost"])
    status="invalid"
    if valid:
        for field in ("before","after","ratio","delta"):
            close(entry[field],median(t["old"][field] for t in point[1:]))
        for k in ("old_names","old_block","new_names","new_block"):
            assert entry[k]==(point[0][k] if len({t[k] for t in point})==1 else "")
        comps=[q[ref] for q in point[1:] for ref in ("old","aa")]
        for prefix,a,b in (("","lo","hi"),("joint_","low","high")):
            l,h=min(t[a] for t in comps),max(t[b] for t in comps)
            det=min(t["d"+a] for t in comps)
            close(entry[a],l)
            close(entry[b],h)
            close(entry["d"+a],det)
            slow=confirmed and l>F(6,5)
            fast=confirmed and h<F(10,11)
            assert int(entry[prefix+"loss"])==slow and int(entry[prefix+"gain"])==fast
            assert int(entry[prefix+"plus2"])==(slow and det>2)
            if not prefix:
                status=("unstable" if not confirmed else "loss" if slow else "gain" if fast else
                        "inside" if l>F(10,11) and h<F(11,10) else "open")
    else:
        assert not any(int(entry[k]) for k in TERMS)
    assert entry["status"]==status


def decision(sel,metric,rule,k):
    losses={i for i,t in enumerate(sel) if int(t[metric])}
    alerts={i for i,t in enumerate(sel) if int(t["alarm"])}
    fee=[float(t["cost"]) for t in sel]
    if rule=="uniform":
        def include(n):
            return 1-F(comb(9-n,k),comb(9,k))
        coverage=include(len(losses))
        alarm=include(len(alerts))
        found=alarm*F(len(losses&alerts),len(alerts)) if alerts else F(0)
        probability=[sum(F(comb(8-len(alerts-{i}),j),9*comb(8,j)) for j in range(k)) for i in range(9)]
        tests=sum(probability)
        seconds=sum(v*t for v,t in zip(probability,fee))
    elif rule=="symmetric":
        a=decision(sel,metric,"lower",k)
        b=decision(sel,metric,"upper",k)
        return {name:(a[name]+b[name])*F(1,2) for name in MEASURES}
    else:
        order=[i for i,t in enumerate(sel) if t[rule] and int(t[rule])<=k]
        order.sort(key=lambda i:int(sel[i][rule]))
        assert len(order)==k
        first=next((i for i in order if i in alerts),None)
        coverage=int(not losses.isdisjoint(order))
        alarm=int(first is not None)
        found=int(first in losses)
        tests=order.index(first)+1 if alarm else k
        seconds=sum(fee[i] for i in order[:tests])
    eligible=int(bool(losses))
    return dict(coverage=coverage,eligible=eligible,alarm=alarm,located=found,unconfirmed=alarm-found,
                miss=eligible-found,unsupported=(1-eligible)*alarm,tests=tests,seconds=seconds)


def validate_positions(inputs):
    decisions={(t["pr"],t["domain"],t["set"],t["endpoint"],int(t["budget"]),t["policy"]):t for t in rows("decisions")}
    result=defaultdict(list)
    assert len(decisions)==25515
    for (p,d,j),sel in inputs.items():
        assert [int(t["slot"]) for t in sel]==list(range(9))
        for term in TERMS:
            for k in (1,2,3):
                power=decision(sel,term,"power",k)["located"]
                for strategy in RULES:
                    q=decisions.pop((p,d,j,term,k,strategy))
                    x=decision(sel,term,strategy,k)
                    for name,z in x.items():
                        close(q[name],z)
                    x["power_only"]=power*(1-x["located"])
                    x["other_only"]=(1-power)*x["located"]
                    x["difference"]=power-x["located"]
                    result[p,d,term,k,strategy].append(x)
    assert not decisions and len(result)==3483
    changes=defaultdict(list)
    for v in rows("changes"):
        key=(v["pr"],v["domain"],v["endpoint"],int(v["budget"]),v["policy"])
        group=result.pop(key)
        n=len(group)
        stats={col:sum(q[col] for q in group)*F(1,n) for col in group[0]}
        stats.update(sets=n,ever=int(any(q["eligible"] for q in group)))
        for field,z in stats.items():
            close(v[field],z)
        changes[v["panel"],*key[1:]].append(stats)
        if v["panel"]=="light" and v["admit"]=="1":
            changes["light_admit",*key[1:]].append(stats)
    assert not result
    totals=rows("panels")
    assert len(totals)==648
    for t in totals:
        k=(t["panel"],t["domain"],t["endpoint"],int(t["budget"]),t["policy"])
        data=changes.pop(k,[])
        assert int(t["prs"])==len(data)
        for field in (*MEASURES,"sets","ever","power_only","other_only","difference"):
            close(t[field],sum(y[field] for y in data))
        for col,accept in (("power_better",lambda x:x>0),("other_better",lambda x:x<0),("same",lambda x:x==0)):
            assert int(t[col])==sum(accept(row["difference"]) for row in data)
    assert not changes


def validate_centers(groups):
    descriptors={(q["pr"],q["domain"],q["set"],q["center"]):q for q in rows("triples")}
    assert len(descriptors)==945
    combined=defaultdict(list)
    for (p,d,j),seq in groups.items():
        for i,n in enumerate(NAMES):
            q=descriptors.pop((p,d,j,n))
            v=seq[3*i:3*i+3]
            l,c,u=v
            assert q["center_id"]==c["index"] and q["value"]==c["value"]
            for col,point in zip(("lower","at","upper"),v,strict=True):
                assert q[col+"_label"]==point["status"]
                if point["ratio"]: close(q[col+"_ratio"],point["ratio"])
            for key in ("valid","stable"):
                assert int(q[key])==all(int(t[key]) for t in v)
            for key in ("old_names","new_names","old_block","new_block"):
                parts={t[key] for t in v}
                assert q[key+"_changed"]==("" if "" in parts else str(int(len(parts)>1)))
            for test in ("","joint_"):
                slow,fast=test+"loss",test+"gain"
                assert int(q[slow])==any(int(t[slow]) for t in v)
                for col,start,end in (("forward",fast,slow),("reverse",slow,fast)):
                    assert int(q[test+col])==int(c[start])*max(int(l[end]),int(u[end]))
            assert int(q["losses"])==sum(int(a["loss"]) for a in v)
            assert int(q["gains"])==sum(int(a["gain"]) for a in v)
            combined[c["panel"],d,n].append(q)
            if c["panel"]=="light" and int(c["admit"]):
                combined["light_admit",d,n].append(q)
    assert not descriptors
    for t in rows("centers"):
        group=combined.pop((t["panel"],t["domain"],t["center"]),[])
        assert int(t["sets"])==len(group) and int(t["prs"])==len({q["pr"] for q in group})
        for k in ("valid","stable","losses","gains","loss","forward","reverse","joint_loss","joint_forward","joint_reverse"):
            assert int(t[k])==sum(int(q[k]) for q in group)
            assert int(t[k+"_prs"])==len({q["pr"] for q in group if int(q[k])})
        for k in ("old_names","new_names","old_block","new_block"):
            v=[q[k+"_changed"] for q in group if q[k+"_changed"]!=""]
            assert (int(t[k+"_changed"]),int(t[k+"_changed_observed"]))==(sum(map(int,v)),len(v))
    assert not combined


def main():
    assert __debug__
    assert 20*45360*sum(comb(31,k) for k in range(3))<=2**31<20*45360*sum(comb(31,k) for k in range(4))
    grid=design_check()
    gate={t["pr"]:1 for t in read(TABLES/"augment_panels.csv")}
    gate.update({q["pr"]:int(q["primary_admission"]) for q in read(TABLES/"light_panels.csv") if
                 q["phase"]=="graph" and q["pr"]!="1846"})
    assert set(gate)==set(grid)
    runs={(q["pr"],int(q["index"]),int(q["run"])):q for q in rows("runs")}
    inputs={(q["pr"],int(q["index"])):q for q in rows("cells")}
    assert len(runs)==8505 and len(inputs)==2835
    groups=defaultdict(list)
    for p,cases in grid.items():
        series=[archives(p,cases,r,runs) for r in range(4)]
        for j,t in cases.items():
            e=inputs.pop((p,j))
            assert all(e[key]==val for key,val in t.items())
            verify_cell(e,[r[j] for r in series[:3]],gate[p])
            groups[p,t["domain"],t["set"]].append(e)
    assert not inputs and not runs
    validate_centers(groups)
    validate_positions(groups)
    print("Verified 88 logs, 2,835 inputs, 945 triples, 25,515 decisions and 648 aggregates.")


if __name__=="__main__":
    main()
