"""Recompute all classification decisions from eight FBGEMM logs with the standard library."""
from collections import Counter,defaultdict
import csv
from fractions import Fraction as F
import gzip
import hashlib
import json
from math import comb,isclose
from pathlib import Path
from random import Random
from statistics import mean,median

BASE=Path(__file__).resolve().parent
DATA=BASE/"results"
ARMS=["old","aa","new","off","thread"]
PHASES=["write","repeat","module8","module64"]
ENDPOINTS={"change":["old","aa","new"],"option":["off","new"],
           "retained":["old","aa","off"],"force":["off","thread"]}
PATHS={"parent":["old","aa"],"off":["off"],"new":["new"],"thread":["thread"]}


def read(name,path=BASE):
    with (path/(name+".csv")).open(newline="") as f:
        return list(csv.DictReader(f))


def table(key):
    return read("bags_"+key,DATA/"tables")


def asserted(t,v):
    assert isclose(float(t),float(v),rel_tol=2e-13,abs_tol=2e-13),(t,v)


def launch(t,nodes,arm,n_sm):
    m,b,w=int(t["used"])+int(t["padding"]),int(t["bags"]),int(t["bits"])
    length=m//b
    aligned=m%b==0 and length*w%512==0
    lanes=length//((length+31)//32) if length else 0
    cutoff=(4096 if aligned else 2048)*lanes
    route=length<3 or (length<=72 and b>=cutoff)
    assert (length,aligned,cutoff,route)==(int(t["avg"]),t["aligned"]=="1",int(t["threshold"]),t["new"]=="thread")
    single=arm=="thread" or (arm=="new" and route)
    per=1024 if single else 8
    x,=[k for k in nodes if "bounds_check_indices_kernel_" in k.get("kernel","")]
    assert x["kind"]==x["status"]==0 and ("thread_per_bag" in x["kernel"])==single
    assert x["grid"]==[min(64*n_sm,(b+per-1)//per),1,1] and x["block"]==([1024,1,1] if single else [32,8,1])
    assert ("IlLb0E" if w==64 else "IiLb0E") in x["kernel"]
    assert ("BoundsCheckModeE1EE" if t["pr"]=="6835" else "BoundsCheckModeE7EE") in x["kernel"]


def raw(grid):
    builds=read("bags_builds",DATA)
    sections=read("bags_sections",DATA)
    assert len(builds)==8 and len(sections)==60 and len({t["compiler"] for t in builds})==1
    assert all(t["new"]==t["off"]==t["thread"] and int(t["size"])>0 for t in sections)
    sources=read("bags_sources")
    for p in ("6835","7021"):
        old,landed,head=[next(t for t in sources if t["pr"]==p and t["side"]==key) for key in ("old","new","pr")]
        assert old["source"]!=landed["source"]==head["source"]
        assert old["revision"]==landed["parent"] and landed["revision"]==head["first_parent"]
    utilities={int(x["index"]):x["offsets"] for x in read("bags_upstream")}
    assert len(utilities)==78
    timing={}
    evidence={}
    probes=0
    for p in (6835,7021):
        groups=defaultdict(list)
        for i,t in grid.items():
            if int(t["pr"])==p:
                groups[int(t["group"])].append(i)
        for r in (3,0,1,2):
            folder=DATA.parent/"attempts/bags_preflight" if r==3 else DATA/"bags"
            with gzip.open(folder/f"{p}-{r}.jsonl.gz","rt") as f:
                v=[json.loads(line) for line in f]
            seed=5031991+10037*p+2137*r
            assert v[0]["kind"]=="env" and v[0]["seed"]==seed and v[-1]["kind"]=="done"
            for name,h in v[0]["digest"].items():
                possible=[BASE/name,BASE.parent/"pilot"/name,*(BASE/"provenance").glob("*/"+name)]
                assert any(x.is_file() and hashlib.sha256(x.read_bytes()).hexdigest()==h for x in possible)
            assert all(t.get("hw",{}).get("other",0)==0 for t in v)
            assert v[-2]["kind"]=="complete" and v[-2]["failures"]==[]
            assert v[1]["builds"]==[q for q in builds if int(q["pr"])==p]
            assert v[1]["sections"]==[q for q in sections if int(q["pr"])==p]
            ids=sorted(groups)
            Random(seed).shuffle(ids)
            assert ids==v[1]["order"]
            blocks=defaultdict(list)
            for x in v[2:-2]:
                blocks[x["group"]].append(x)
            assert list(blocks)==ids
            for uid,rows in blocks.items():
                items=groups[uid]
                assert rows[0]["kind"]=="open" and rows[-1]["kind"]=="close" and rows[-1]["valid"]
                assert [grid[i] for i in items]==[{k:str(a) for k,a in u.items()} for u in rows[0]["cases"]]
                info=rows[1]
                assert info["views"][0]["ptr"]==info["views"][1]["ptr"]==info["addr"]["indices"]
                assert info["views"][1]["n"]-1==info["views"][0]["n"]==int(grid[items[0]]["used"])
                expected=set()
                for i in items:
                    rec=info["items"][str(i)]
                    evidence[i,r]=rec
                    if i in utilities:
                        assert rec["offsets"]==utilities[i]
                    for scope in ["op"]+(PHASES[2:] if grid[i]["module"]=="1" else []):
                        for arm in (ARMS if scope=="op" else ARMS[:4]):
                            expected.add((i,scope,arm))
                traces=rows[2]["graphs"]
                need={(s,int(grid[i]["padding"]),a) for i,s,a in expected}
                assert len(need)==len(traces)
                for graph in traces:
                    need.remove((graph["scope"],graph["padding"],graph["arm"]))
                    case=next(grid[i] for i in items if int(grid[i]["padding"])==graph["padding"])
                    launch(case,graph["nodes"],graph["arm"],v[1]["sm"])
                for row,stage in ((rows[3],"before"),(rows[-2],"after")):
                    assert row["stage"]==stage and row["valid"] and len(row["seen"])==len(expected)
                    assert {(t["index"],t["scope"],t["arm"]) for t in row["seen"]}==expected
                    assert all(t["intact"] and t["exact"] and t["warning"]==0 for t in row["seen"])
                if r==3:
                    assert len(rows)==7 and rows[4]["kind"]=="negative"
                    assert all(x["count"]==3 and x["repaired"] for x in rows[4]["probes"])
                    probes+=len(rows[4]["probes"])
                    continue
                for j,x in enumerate(rows[4:-2]):
                    s=PHASES[j]
                    assert x["phase"]==s and len(x["order"])==31
                    rng=Random(seed+13271*uid+927587*j)
                    keys=[]
                    for i in items:
                        if j>1 and grid[i]["module"]=="0":
                            continue
                        q={}
                        for a in (ARMS if j<2 else ARMS[:4]):
                            k=f"{i}:{a}"
                            keys.append(k)
                            q[a]=[round(z*1e6) for z in x["samples"][k]]
                            assert len(q[a])==31 and min(q[a])>0
                        assert (i,s,r) not in timing
                        timing[i,s,r]=q
                    assert set(keys)==set(x["samples"]) and all(z==rng.sample(keys,len(keys)) for z in x["order"])
    assert len(timing)==3*968 and probes>0
    return timing,evidence,probes


def ratio(a,b):
    return [F(y,x) for x,y in zip(a,b,strict=True)]


def diff(a,b):
    return [F(y-x,1000000) for x,y in zip(a,b,strict=True)]


def drift(x,op):
    m=median(ratio(x["old"],x["aa"]))
    if op:
        return not (F(20,21)<=m<=F(21,20) or abs(median(diff(x["old"],x["aa"])))<2)
    return abs(m-1)>=F(1,100)


def verify(t,timing,case):
    s,name=t["phase"],t["test"]
    start=int(t["index" if case else "source"])
    last=None if case else int(t["target"])
    direct=t.get("kind")=="direct"
    op=s in PHASES[:2]
    lower,upper,loss=(F(10,11),F(11,10),F(6,5)) if op else (F(99,100),F(101,100),F(101,100))
    effects=[]
    rejected=False
    for r in range(3):
        x=timing[start,s,r]
        y=None if case else timing[last,s,r]
        vals=[]
        if r>0 and (drift(x,op) or (y and drift(y,op))):
            rejected=True
        refs=PATHS[name] if direct else ENDPOINTS[name][:-1]
        for a in refs:
            if direct:
                z,g=ratio(x[a],y[a]),diff(x[a],y[a])
            else:
                b=ENDPOINTS[name][-1]
                z,g=ratio(x[a],x[b]),diff(x[a],x[b])
                if not case:
                    z=[v/u for u,v in zip(z,ratio(y[a],y[b]))]
                    g=[v-u for u,v in zip(g,diff(y[a],y[b]))]
            vals.append((sorted(z),sorted(g)))
        if r:
            effects.extend(vals)
        else:
            assert int(t["alarm"])==(vals[0][0][15]>loss)
        asserted(t[f"ratio{r}"],mean(v[15] for v,u in vals))
        asserted(t[f"gap{r}"],mean(u[15] for v,u in vals))
    assert int(t["stable"])==1-int(rejected)
    asserted(t["ratio"],mean(z[15] for z,g in effects))
    asserted(t["gap"],mean(g[15] for z,g in effects))
    for tag,k in (("",10),("joint_",2)):
        lo=min(v[0][k] for v in effects)
        hi=max(v[0][30-k] for v in effects)
        gap=min(v[1][k] for v in effects)
        asserted(t[tag+"lo"],lo)
        asserted(t[tag+"hi"],hi)
        asserted(t[tag+"dlo"],gap)
        asserted(t[tag+"dhi"],max(v[1][30-k] for v in effects))
        label="unstable" if rejected else "loss" if lo>loss else "gain" if hi<lower else "inside" if lower<lo<=hi<upper else "open"
        assert t[tag+"label"]==label and int(t[tag+"plus2"])==(label=="loss" and gap>2)


def main():
    assert sum(comb(31,i) for i in range(3))*150000*20<=2**31
    grid={int(t["index"]):t for t in read("bags_grid")}
    edges=read("bags_pairs")
    assert list(grid)==list(range(438)) and len(edges)==268
    timing,evidence,probes=raw(grid)
    effects=table("effects")
    pairs=table("contrasts")
    assert (len(effects),len(pairs))==(968*4-92,600*8-128)
    for t in effects:
        verify(t,timing,True)
    for t in pairs:
        verify(t,timing,False)
    single={(t["index"],t["phase"]):t for t in effects if t["test"]=="change"}
    assert len(single)==968
    for t in table("cells"):
        q=single[t["index"],t["phase"]]
        assert all(q[k]==v for k,v in t.items() if k in q)
    changes={(t["source"],t["target"],t["phase"],t["kind"],t["test"]):t for t in pairs}
    assert len(changes)==len(pairs)
    menu=table("pairs")
    assert len(menu)==600
    for t in menu:
        i,j,s=t["source"],t["target"],t["phase"]
        x,y=grid[int(i)],grid[int(j)]
        assert t["switch"]==str(int(x["new"]!=y["new"]))
        if t["category"]=="unused":
            assert x["group"]==y["group"] and (x["padding"],y["padding"])==("0","1")
            assert (t["switch"]=="1")==(int(x["boundary"]) in (2,3,4))
        for r in range(4):
            u,v=evidence[int(i),r],evidence[int(j),r]
            if t["category"]!="order":
                assert u["flat"]==v["flat"]
            if t["category"]!="length":
                assert u["histogram"]==v["histogram"]
                if s in PHASES[2:]:
                    assert u["outputs"][s]["canonical"]==v["outputs"][s]["canonical"]
            if t["category"]=="unused":
                assert u["offsets"]==v["offsets"]
        for tag in ("","joint_"):
            a,b=single[i,s][tag+"label"],single[j,s][tag+"label"]
            assert int(t[tag+"gain_loss"])==((a,b)==("gain","loss"))
            assert int(t[tag+"loss_gain"])==((a,b)==("loss","gain"))
            def label(path):
                return changes[i,j,s,"direct",path][tag+"label"]
            fixed=s in PHASES[:2] and label("thread")==label("off")=="inside"
            assert int(t[tag+"fixed"])==fixed
            assert int(t[tag+"resolved"])==(fixed and label("new") in ("loss","gain"))
    print("FBGEMM, 8 logs, 438 inputs, 968 settings, 600 paired views,",probes,"negative controls,",len(effects)+len(pairs),"effects checked")


if __name__=="__main__":
    main()
