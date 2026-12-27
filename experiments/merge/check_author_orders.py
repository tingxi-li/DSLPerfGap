"""Complement check_neighbors.py. Recompute finite-menu bounds and public-first decisions.

No local module imports. The printed speeds and edit membership are
audited separately in check_neighbors.py. Here we use the fixed ledger
and the printed pass flag for each public example.
"""
from collections import Counter,defaultdict
import csv
from fractions import Fraction as F
from gzip import open as decompress
import json
from math import isclose,prod
from pathlib import Path
from random import Random

HERE=Path(__file__).resolve().parent
RAW=HERE/"results"
TABLE=RAW/"tables"
MODES={"replay":(False,False),"alarms":(True,False),"costs":(False,True),"actual":(True,True)}
LIMITS={"count":(1,2),"seconds":(.25,1.),"fraction":(.25,1.)}


def same(a,b):
    assert isclose(float(a),float(b),abs_tol=1e-10,rel_tol=1e-10),(a,b)


def table(name,path=TABLE):
    with (path/(name+".csv")).open(encoding="utf-8",newline="") as f:
        return list(csv.DictReader(f))


def raw(path,p):
    with decompress(path,"rt",encoding="utf-8") as src:
        body=[json.loads(line) for line in src]
    assert body[0]["kind"]=="env" and body[-1]["kind"]=="done" and body[-2]["kind"]=="complete"
    assert all(x["hw"]["other"]==0 for x in body if "hw" in x)
    head=body[1]
    assert head["pr"]==p and head["phase"]==("direct" if p==10441 else "graph")
    out={}
    ids=head["indices"]
    assert len(ids)==head["n"]==len(set(ids))==body[-2]["count"]
    for t in body[2:-2]:
        idx=t["index"]
        assert ids[t["pos"]]==idx
        if t["kind"]=="open_input":
            params=t["q"] if isinstance(t["q"],dict) else json.loads(t["q"])
            out[idx]=dict(q=params,ok=True)
        elif t["kind"] in ("reference","check","invalid","finish"):
            out[idx]["ok"] &= t.get("valid",False)
        elif t["kind"]=="time" and t["phase"]==head["phase"]:
            x,old,dup=[[int(round(z*1000000)) for z in t["samples"][k]] for k in ("new","old","aa")]
            assert len(x)==len(old)==len(dup)==len(t["order"])==31
            assert not any(sorted(v)!=sorted(t["samples"]) for v in t["order"])
            assert t["inner"]==1 and t["prep"]=="evict"
            pairs=sorted(F(z,y) for z,y in zip(dup,old))
            delay=sorted(z-y for z,y in zip(dup,old))
            ratios=[sorted(F(z,y) for z,y in zip(x,s)) for s in (old,dup)]
            deltas=[sorted(z-y for z,y in zip(x,s)) for s in (old,dup)]
            out[idx].update(stable=(F(20,21)<=pairs[15]<=F(21,20) or abs(delay[15])<2000000),
                            point=ratios[0][15],lo=min(a[10] for a in ratios),
                            low=min(a[2] for a in ratios),high=max(a[-3] for a in ratios),
                            dlo=min(a[2] for a in deltas),dhi=max(a[-3] for a in deltas),
                            order=t["order"])
        elif t["kind"]=="close_input":
            rec=out[idx]
            assert t["ok"]==rec["ok"] and t["cost"]>0
            rec["cost"]=t["cost"]
            rec["alert"]=int(rec["ok"] and rec["point"]>F(6,5))
    assert list(out)==ids
    assert [j for j,a in out.items() if not a["ok"]]==body[-2]["failures"]
    return head,out


def full():
    pubs={}
    panels={}
    for row in table("neighbors_panels"):
        if row["primary"]=="1":
            p=int(row["pr"])
            pubs[p]=int(row["public"])
            panels[p]=row["sample"]
    assert len(pubs)==17 and sum(pubs.values())==171
    truth={}
    before={}
    manifest={}
    for p,n in pubs.items():
        logs=[]
        for r in range(3):
            head,tasks=raw(RAW/"neighbors"/f"{p}-{r}.jsonl.gz",p)
            assert manifest.setdefault(p,head["builds"])==head["builds"]
            logs.append(tasks)
        before[p]=logs[0]
        for i in logs[0]:
            a,b,c=[t[i] for t in logs]
            ok=a["ok"] and b["ok"] and c["ok"] and b["stable"] and c["stable"]
            loss=ok and min(b["lo"],c["lo"])>F(6,5)
            item=dict(loss=int(loss),good=0,bad=0,extra=0,maybe=True,slow=True,plus=True)
            if ok:
                low,high=min(b["low"],c["low"]),max(b["high"],c["high"])
                item.update(good=int(high<F(10,11)),bad=int(low>F(6,5)),
                            extra=int(low>F(6,5) and min(b["dlo"],c["dlo"])>2000000),
                            maybe=low<F(10,11),slow=high>F(6,5),plus=high>F(6,5) and max(b["dhi"],c["dhi"])>2000000)
            truth[p,i]=item
    assert len(truth)==2455
    return pubs,panels,before,manifest,truth


def bounds(truth,panels):
    links=defaultdict(Counter)
    for e in table("neighbors_links"):
        if e["primary"]!="1":
            continue
        p,i,j=[int(e[k]) for k in ("pr","origin","target")]
        src=truth[p,i]
        dst=truth[p,j]
        candidate=float(e["published"])>=1.1
        hit=candidate and src["good"]
        maybe=candidate and src["maybe"]
        keys=["all"]
        if abs(int(e["before"])-int(e["after"]))==1:
            keys.extend(["unit","unit_"+e["kind"],"increment" if int(e["before"])<int(e["after"]) else "decrement"])
            if e["overlap"]=="new":
                keys.append("unit_outside")
        for k in ("boundary","half","small"):
            if e[k]=="1":
                keys.append(k)
        for k in keys:
            links[p,k].update(dict(loss_established=dst["bad"],loss_outer=dst["slow"],
                                   reverse_established=hit*dst["bad"],reverse_outer=maybe*dst["slow"],
                                   extra_established=hit*dst["extra"],extra_outer=maybe*dst["plus"]))
    for row in table("neighbors_bounds"):
        if row["pr"]=="panel":
            selected=[v for (p,k),v in links.items() if panels[p]==row["sample"] and k==row["edits"]]
            same(len(selected),row["changes"])
            for m in ("loss","reverse","extra"):
                for suffix in ("_established","_outer"):
                    same(row[m+suffix+"_prs"],sum(bool(t[m+suffix]) for t in selected))
        else:
            v=links[int(row["pr"]),row["edits"]]
            assert v
            for k,a in v.items():
                same(row[k],a)
    print("Checked simultaneous bounds for both panels")


def gate(data,n):
    if not all(data[i]["ok"] for i in range(n)):
        return False
    r=[data[i]["point"] for i in range(n)]
    return max(r)<=F(6,5) and prod(r)<=F(10,11)**n


def simulate(q,ids,sample,prior,fresh,truth,n,expected,aggregate):
    p,r,policy=int(q["pr"]),int(q["round"]),q["rule"]
    harm=int(any(truth[p,i]["loss"] for i in prior if i>=n))
    for kind,limits in LIMITS.items():
        for limit in limits:
            results={}
            for method,(new_alert,new_cost) in MODES.items():
                alerts=fresh if new_alert else prior
                bills=fresh if new_cost else prior
                suite=sum(bills[i]["cost"] for i in ids[:-2])
                cap=suite*limit if kind=="fraction" else limit if kind=="seconds" else float("inf")
                attempted=[]
                elapsed=0
                trigger=""
                loc=late=0
                for i in ids[n:n+(int(limit) if kind=="count" else 2)]:
                    if elapsed>=cap:
                        break
                    attempted.append(i)
                    elapsed+=bills[i]["cost"]
                    if alerts[i]["alert"]:
                        if elapsed<=cap:
                            trigger=str(i)
                            loc=truth[p,i]["loss"]
                        else:
                            late=1
                        break
                admitted=int(gate(alerts,n))
                record=dict(suite_seconds=suite,seconds=elapsed,expense_ratio=elapsed/suite,
                            tests=len(attempted),late=late,alarm=int(bool(trigger)),
                            located=loc,hit=harm*int(bool(trigger)),admitted=admitted,
                            admitted_located=admitted*loc,over=int(elapsed>cap),
                            over_seconds=max(0,elapsed-cap),missed_location=harm-loc)
                record.update(unsupported=record["alarm"]-record["hit"],miss=harm-record["hit"],
                              unconfirmed=record["hit"]-loc)
                results[method]=loc
                record.update(changed_location=int(loc!=results["replay"]))
                t=expected.pop((p,r,policy,kind,limit,method))
                assert t["first"]==trigger
                for k,v in record.items():
                    same(t[k],v)
                    aggregate[sample,policy,kind,limit,method][k]+=v/3


def orders(pubs,panels,before,manifest,truth):
    expected={(int(r["pr"]),int(r["round"]),r["policy"],r["kind"],float(r["limit"]),r["method"]):r
              for r in table("author_decisions")}
    assert len(expected)==408*24
    plans=table("author_order_plan",HERE)
    assert len(plans)==408
    rules=sorted(set(x["rule"] for x in plans))
    assert len(rules)==8
    draws={p:{} for p in pubs}
    for t in table("neighbors_order",HERE):
        draws[int(t["pr"])][int(t["index"])]=t
    aggregate=defaultdict(Counter)
    orders={}
    for t in plans:
        p=int(t["pr"])
        n=pubs[p]
        r=int(t["round"])
        rule=t["rule"]
        head,seq=raw(RAW/"author_orders"/f"{p}-{r}-{rule}.jsonl.gz",p)
        assert manifest[p]==head["builds"] and (head["rule"],head["run"])==(rule,r)
        assert head["input_seed"]==100000*p+10000*(r+4)+7649
        ids=list(range(n))
        Random(7410027+p*100000+(r+4)*10007).shuffle(ids)
        if rule=="uniform":
            more=sorted(draws[p])
            Random(97200491+1000*p+r).shuffle(more)
        else:
            more=sorted(draws[p],key=lambda i:int(draws[p][i][rule]))
        assert list(seq)==ids+more[:2]
        assert ids==list(map(int,t["suite"].split())) and more[:2]==[int(t["first"]),int(t["second"])]
        for i,v in seq.items():
            assert v["q"]==before[p][i]["q"]
            if v["ok"]:
                assert orders.setdefault((p,r,i),v["order"])==v["order"]
        simulate(t,list(seq),panels[p],before[p],seq,truth,n,expected,aggregate)
    assert not expected
    for row in table("author_summary"):
        fields=row["sample"],row["policy"],row["kind"],float(row["limit"]),row["method"]
        data=aggregate.pop(fields)
        for k,v in data.items():
            same(row[k],v)
    assert not aggregate
    print("Checked 408 separate jobs, 9,792 decisions and 384 summary rows")


if __name__=="__main__":
    if not __debug__:
        raise SystemExit("Run without -O")
    result=full()
    bounds(result[-1],result[1])
    orders(*result)
