"""Audit #6998 without PyTorch, NumPy, model artifacts or a GPU."""
from collections import Counter,defaultdict
import csv
from fractions import Fraction as F
import gzip
from hashlib import sha256
import json
from math import comb,isclose
from pathlib import Path
from random import Random
from statistics import mean,median

BASE=Path(__file__).resolve().parent
DATA=BASE/"results"
TIMES=("write","repeat","sync")
TESTS={"change":("old","aa","new"),"alone":("old","aa","one"),"parallel":("one","two"),
       "revised":("old","aa","skip"),"avoid":("new","skip")}


def read(key,d=BASE):
    with (d/(key+".csv")).open(newline="") as f:
        return list(csv.DictReader(f))


def table(k):
    return read("segments_"+k,DATA/"tables")


def labels(t,s):
    a=["old","aa","new"]
    if s!="sync" and t["dtype"]!="f32":
        if t["family"] not in ("lengths","lists"):
            a+=["one","two"]
        if t["family"]!="long":
            a+=["skip"]
    return a


def launch(trace,a,t):
    n,m=int(t["values"]),int(t["segments"])
    y=max(1,min((n//m+4095)//4096,4096//m)) if t["dtype"]!="f32" else 1
    assert y==int(t["y"])
    if a not in ("new","skip"):
        y=2 if a=="two" else 1
    h,=[v for v in trace if "_segment_sum_csr_cuda_kernel" in v.get("kernel","")]
    assert h["kind"]==h["status"]==0 and h["block"]==[256,1,1] and h["grid"]==[m,y,1]
    assert len(trace)==1+(y>1)


def logs(grid):
    builds=read("segments_builds",DATA)
    sect=read("segments_sections",DATA)
    assert len(builds)==5 and len({t["headers"] for t in builds})==1
    assert sect and all(t["new"]==t["one"]==t["two"] for t in sect)
    old,new,head=read("segments_sources")
    assert old["source"]!=new["source"]==head["source"] and old["revision"]==new["parent"]
    assert new["revision"]==head["first_parent"] and new["test"]==head["test"]!=old["test"]
    samples={}
    meta={}
    groups=defaultdict(list)
    for i,t in grid.items():
        groups[int(t["group"])].append(i)
    for r in (3,0,1,2):
        folder=DATA.parent/"attempts/segments_preflight" if r==3 else DATA/"segments"
        with gzip.open(folder/f"6998-{r}.jsonl.gz","rt") as f:
            q=[json.loads(line) for line in f]
        seed=692038177+31997*r
        assert q[0]["kind"]=="env" and q[0]["seed"]==seed
        for key,h in q[0]["digest"].items():
            files=[BASE/key,BASE.parent/"pilot"/key,*(BASE/"provenance").glob("*/"+key)]
            assert any(p.is_file() and sha256(p.read_bytes()).hexdigest()==h for p in files)
        assert q[-1]["kind"]=="done" and q[-2]["kind"]=="complete" and not q[-2]["failures"]
        assert all(t.get("hw",{}).get("other",0)==0 for t in q)
        assert q[1]["sources"]==[old,new,head] and q[1]["builds"]==builds and q[1]["sections"]==sect
        plan=sorted(groups)
        Random(seed).shuffle(plan)
        records=defaultdict(list)
        for v in q[2:-2]:
            assert v["pr"]==6998 and v["run"]==r
            records[v["group"]].append(v)
        assert plan==list(records)==q[1]["order"]
        for gid,z in records.items():
            items=groups[gid]
            assert [grid[i] for i in items]==[{k:str(v) for k,v in t.items()} for t in z[0]["cases"]]
            assert z[-1]["kind"]=="close" and z[-1]["valid"]
            expected={}
            checks=set()
            for i in items:
                x=grid[i]
                m,n=int(x["segments"]),int(x["values"])
                v=z[1]["items"][str(i)]
                assert v["bags"]==m and v["used"]*int(x["batch"])==n
                assert v["bound"]<(2**24 if x["dtype"]=="f32" else 2**31)
                meta[i,r]=v
                for a in labels(x,"graph"):
                    expected[m,n,a]=x
                    checks.add((i,"graph",a))
                if x["sync"]=="1":
                    for a in labels(x,"sync"):
                        checks.add((i,"sync",a))
            for trace in z[2]["graphs"]:
                a=trace["arm"]
                launch(trace["trace"],a,expected.pop((trace["segments"],trace["values"],a)))
            assert not expected
            for j,phase in ((3,"before"),(-2,"after")):
                assert z[j]["stage"]==phase and z[j]["valid"]
                observed=z[j]["checks"]
                assert all(v["untouched"] and v["exact"] and v["guards"] for v in observed)
                assert len(observed)==len(checks) and {(v["index"],v["mode"],v["arm"]) for v in observed}==checks
            if r==3:
                assert len(z)==6
                continue
            for j,tm in enumerate(z[4:-2]):
                s=TIMES[j]
                assert tm["phase"]==s and len(tm["order"])==31
                rng=Random(seed+15601*gid+422153*j)
                domain=[]
                for i in items:
                    x=grid[i]
                    if j==2 and x["sync"]=="0":
                        continue
                    bank={}
                    for a in labels(x,s):
                        k=f"{i}:{a}"
                        domain.append(k)
                        bank[a]=[round(y*1000000) for y in tm["samples"][k]]
                        assert min(bank[a])>0 and len(bank[a])==31
                    samples[i,s,r]=bank
                assert set(domain)==set(tm["samples"])
                assert all(b==rng.sample(domain,len(domain)) for b in tm["order"])
    assert len(samples)==1145*3 and len(meta)==459*4
    return samples,meta


def compare(x,y):
    return [F(b,a) for a,b in zip(x,y)],[F(b-a,10**6) for a,b in zip(x,y)]


def stable(values):
    r,d=compare(values["old"],values["aa"])
    return F(20,21)<=median(r)<=F(21,20) or abs(median(d))<2


def same(x,y):
    assert isclose(float(x),float(y),abs_tol=2e-12,rel_tol=2e-12)


def test(t,samples):
    s,name=t["phase"],t["test"]
    i=int(t.get("index",t.get("source")))
    j=None if "index" in t else int(t["target"])
    good=True
    contrasts=[]
    for r in range(3):
        left=samples[i,s,r]
        right=samples[j,s,r] if j is not None else None
        if r>0:
            good=good and stable(left) and (right is None or stable(right))
        parts=[]
        if j is None:
            dest=TESTS[name][-1]
            parts=[compare(left[a],left[dest]) for a in TESTS[name][:-1]]
        elif name=="interaction":
            for a in ("old","aa"):
                ratios,gaps=compare(left[a],right[a])
                other,delay=compare(left["new"],right["new"])
                parts.append(([x/y for x,y in zip(other,ratios)],[x-y for x,y in zip(delay,gaps)]))
        else:
            parts=[compare(left[a],right[a]) for a in (("old","aa") if name=="old" else (name,))]
        if r>0:
            contrasts+=parts
        else:
            assert int(t["alarm"])==(median(parts[0][0])>F(6,5))
        same(t[f"ratio{r}"],mean(median(x) for x,y in parts))
        same(t[f"gap{r}"],mean(median(y) for x,y in parts))
    same(t["ratio"],mean(median(x) for x,y in contrasts))
    same(t["gap"],mean(median(y) for x,y in contrasts))
    assert good==int(t["stable"])
    for prefix,k in (("",10),("joint_",2)):
        lo=min(sorted(x)[k] for x,y in contrasts)
        hi=max(sorted(x)[30-k] for x,y in contrasts)
        delay=min(sorted(y)[k] for x,y in contrasts)
        same(t[prefix+"lo"],lo)
        same(t[prefix+"hi"],hi)
        same(t[prefix+"dlo"],delay)
        same(t[prefix+"dhi"],max(sorted(y)[30-k] for x,y in contrasts))
        label=("unstable" if not good else "loss" if lo>F(6,5) else "gain" if hi<F(10,11)
               else "inside" if lo>F(10,11) and hi<F(11,10) else "open")
        assert label==t[prefix+"label"] and int(t[prefix+"plus2"])==(label=="loss" and delay>2)


def main():
    assert sum(comb(31,k) for k in range(3))*180000*20<=2**31
    grid={int(t["index"]):t for t in read("segments_grid")}
    assert list(grid)==list(range(459))
    samples,meta=logs(grid)
    effects=table("effects")
    contrasts=table("contrasts")
    assert (len(effects),len(contrasts))==(3597,4098)
    for v in effects+contrasts:
        test(v,samples)
    source={(t["index"],t["phase"]):t for t in effects if t["test"]=="change"}
    cases=table("cells")
    assert len(cases)==len(source)==1145
    for c in cases:
        t=source[c["index"],c["phase"]]
        assert all(t[k]==c[k] for k in t if k in c)
    edges=read("segments_pairs")
    assert len(edges)==374
    assert Counter(t["category"] for t in edges if t["switch"]=="1")=={"cross":30,"empty":30}
    for v in edges:
        i,j=int(v["source"]),int(v["target"])
        assert int(v["switch"])==(grid[i]["y"]!=grid[j]["y"])
        if v["category"] in ("empty","placebo"):
            assert int(grid[j]["segments"])==int(grid[i]["segments"])+1
        for r in range(4):
            x,y=meta[i,r],meta[j,r]
            if v["category"] in ("empty","placebo","skew","histogram","imbalance"):
                assert x["data"]==y["data"]
            if v["category"] in ("empty","placebo","histogram","order"):
                assert x["canonical"]==y["canonical"]
            if v["category"] in ("histogram","order"):
                assert x["histogram"]==y["histogram"]
    direct={(t["edge"],t["phase"],t["test"]):t for t in contrasts}
    paired=table("pairs")
    assert len(paired)==906
    for v in paired:
        idx,s=v["edge"],v["phase"]
        assert all(v[k]==a for k,a in edges[int(idx)].items())
        for tag in ("","joint_"):
            key=tag+"label"
            fixed=all(direct.get((idx,s,k),{}).get(key)=="inside" for k in ("one","two"))
            assert int(v[tag+"fixed"])==fixed
            assert int(v[tag+"resolved"])==(fixed and direct[idx,s,"new"][key] in ("loss","gain"))
            a,b=[source[v[x],s][key] for x in ("source","target")]
            assert int(v[tag+"gain_loss"])==((a,b)==("gain","loss"))
            assert int(v[tag+"loss_gain"])==((a,b)==("loss","gain"))
    print("Checked #6998, 459 inputs, 1145 timings, 906 pairs and 7695 effects from four raw logs")


if __name__=="__main__":
    main()
