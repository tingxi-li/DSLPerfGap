"""Audit the complement from 56 raw logs with the Python standard library only."""
from collections import Counter,defaultdict
import csv
from fractions import Fraction as Q
import gzip
from hashlib import sha256
import json
from math import comb,isclose
from pathlib import Path
from random import Random
from statistics import median

BASE=Path(__file__).resolve().parent
DATA=BASE/"results"
LANG=(10441,103314,115013,32396)
DETECT=(4233,10891)
CONSUMERS=[(p,m) for p in LANG for m in ("tiny","qwen")]+[
    (p,m) for p in DETECT for m in ("lite","ssd")]+[(125362,"mobile2"),(51131,"srvgg")]
ARMS=("aa","new","old")


def load(name,folder=BASE):
    with (folder/(name+".csv")).open(newline="") as f:
        return list(csv.DictReader(f))


def table(name):
    return load(name,DATA/"tables")


def launch(x):
    if x["kind"]:
        return x["kind"]
    assert x["status"]==0 and x["kernel"] and x["shared"]>=0
    assert min(x["grid"]+x["block"])>0
    return x["kernel"],tuple(x["grid"]),tuple(x["block"]),x["shared"]


def graphs(c,trace):
    paths=["full","local"]+(["site","first"] if c["sites"]>1 else [])
    assert sorted(trace)==sorted(paths)
    z={k:{a:Counter(launch(x) for x in v) for a,v in trace[k].items()} for k in trace}
    for v in z.values():
        assert all(v.values()) and sorted(v)==list(ARMS) and v["old"]==v["aa"]
    background=z["full"]["old"]-z["local"]["old"]
    assert background
    for a in ARMS:
        assert background+z["local"][a]==z["full"][a]
        if "site" in z:
            assert z["site"]["old"]<z["local"]["old"]
            rest=z["local"]["old"]-z["site"]["old"]
            assert background+rest+z["site"][a]==z["first"][a]
    return paths


def matched(p,q,model):
    if not (q["aligned"] and q["finite"]):
        return False
    if p==125362:
        if model:
            return q["labels"] and q["maximum"]<.02 and q["relative"]<.002
        return q["scaled"]<=1 and q["relative"]<.0005
    if p==32396:
        return q["labels"] and q["maximum"]<.0002 and q["normal"]<.0001
    if p==103314 and not model:
        return q["maximum"]<.00001
    return q["exact"]


def passed(c,t):
    model=t["phase"] in ("first","full")
    q=t["checks"]
    good=t["inputs"] and q["aa"]["digest"]==q["old"]["digest"]
    for a in ARMS:
        x=q[a]
        n=(2 if c["pr"] in DETECT else 1) if model else (c["sites"] if t["phase"]=="local" else 1)
        assert len(x["quality"])==n and len(x["digest"])==64
        good=good and x["guards"] and x["written"]
        for u in x["quality"]:
            assert u["ok"]==matched(c["pr"],u,model)
            good=good and u["ok"]
    assert t["valid"]==good
    return good


def metadata(p,m,r,h):
    if p in LANG:
        assets=[x for x in load("warper_assets") if x["model"]==m]
        rows=[x for x in load("warper_documents") if x["model"]==m and int(x["run"])==r]
        rows.sort(key=lambda x:(int(x["group"])%3,int(x["slot"]),(int(x["group"])//3-r)%3))
        assert len(rows)==18
    else:
        if p in DETECT:
            assets=[x for x in load("nms_assets") if x["source"]==m]
        else:
            assets=[x for x in load("unflagged_weights") if x["model"]==m]
        images=load("nms_images")
        actual=images[:3]*3 if r==3 else [x for x in images if x["role"]=="measurement" and int(x["run"])==r]
        rows=[dict(slot=int(t["slot"]),sha256=t["sha256"],id=t["image_id"]) for t in actual]
    assert assets and assets==[{k:str(v) for k,v in t.items()} for t in h["weights"]]
    source="warper_sources" if p in LANG else "unflagged_sources"
    assert h["sources"]==load(source)
    name=("ggml_build" if p==10441 else "ort_builds" if p in DETECT else
          "lanes_builds" if p in (103314,115013,125362) else "framework_builds")
    binaries=[[t.get("revision",t.get("sha")),t.get("library",t.get("compiled"))]
              for t in load(name,DATA) if int(t["pr"])==p]
    assert len(binaries)==2 and sorted(binaries)==sorted(h["upstream"])
    return rows


def design(c,site):
    m,p=c["model"],c["pr"]
    i=c["index"]
    if p in LANG:
        n=128 if p==115013 and i<2 else 512
        assert c["prefix"]==(0 if i<2 or p==115013 else 511)
        expected=(2 if i%2==0 else 8,n,"f16")
        shape=[[expected[0],n,n]] if p==115013 else [[expected[0],32000 if m=="tiny" else 151936]]
    else:
        if p in DETECT:
            expected=(2 if i<2 else 8,320 if m=="lite" else 300,"f16" if i%2 else "f32")
        elif p==125362:
            expected=(1 if i<2 else 8,224 if i%2 else 160,"f32")
        else:
            expected=(1 if i<2 else 4,128 if i%2 else 64,"f32")
        shape=[[expected[0],int(x["c"]),int(x["h"]),int(x["w"])] for x in load("unflagged_sites")
               if x["model"]==m and int(x["width"])==expected[1]]
    assert (c["batch"],c["length"],c["dtype"])==expected
    assert [x["shape"] for x in site]==shape and len(shape)==c["sites"]
    assert all(len(x["input"])==len(x["output"])==64 for x in site)


def gather():
    result=defaultdict(list)
    envs=set()
    changes={int(t["pr"]) for t in table("review_panels") if t["both"]=="1" and t["confirmed"]=="0"}
    changes.update(int(t["pr"]) for t in table("fw_published_panels") if t["paired"]=="1" and t["harm"]=="0")
    assert len(changes)==9 and changes-{77098}=={p for p,m in CONSUMERS}
    for j,(p,m) in enumerate(CONSUMERS):
        for r in range(4):
            where=BASE/"attempts/unflagged_preflight" if r==3 else DATA/"unflagged"
            with gzip.open(where/f"{p}-{m}-{r}.jsonl.gz","rt") as f:
                raw=list(map(json.loads,f))
            env,h=raw[:2]
            envs.add(tuple(str(env[k]) for k in ("gpu","cuda","nvcc","packages","driver")))
            assert env["kind"]=="env" and all(x["hw"]["other"]==0 for x in raw if "hw" in x)
            seed=50371604+6007*j+143509*r
            assert env["seed"]==seed and raw[-1]["kind"]=="done" and raw[-2]["kind"]=="complete"
            for name,digest in env["digest"].items():
                files=[BASE/name,BASE.parent/"pilot"/name,*(BASE/"provenance").glob("*/"+name)]
                assert any(x.is_file() and sha256(x.read_bytes()).hexdigest()==digest for x in files),name
            assert (h["pr"],h["model"],h["run"],h["smoke"])==(p,m,r,r==3)
            ids=metadata(p,m,r,h)
            sequence=list(range(4))
            Random(seed).shuffle(sequence)
            assert [x["index"] for x in h["cases"]]==sequence
            invalid=[]
            for i,index in enumerate(sequence):
                z=[x for x in raw[2:-2] if x["pos"]==i]
                case,setup=z[:2]
                assert case["kind"]=="case" and z[-1]["kind"]=="finish" and setup["kind"]=="setup"
                c=case["c"]
                assert c==h["cases"][i] and (c["pr"],c["model"])==(p,m)
                design(c,case["sites"])
                assert case["ids"]==ids[:c["batch"]] and case["baseline"]==case["instrumented"]
                paths=graphs(c,setup["traces"])
                phases=case["sequence"]
                assert sorted(phases)==sorted(paths)
                check=[x for x in z if x["kind"]=="check"]
                values=[passed(c,x) for x in check]
                timing=[x for x in z if x["kind"]=="time"]
                timed=r!=3 and all(values[:len(paths)])
                assert [x["phase"] for x in timing]==(phases if timed else [])
                assert [(x["phase"],x["stage"]) for x in check]==[
                    (k,s) for s in (["before","after"] if timed else ["before"]) for k in phases]
                assert z[-1]["valid"]==all(values)
                if not all(values):
                    invalid.append(i)
                for k in paths:
                    t=next((t for t in timing if t["phase"]==k),None)
                    result[p,m,index,k].append((all(values),t))
            assert invalid==raw[-2]["failures"] and (r!=3 or not invalid)
    assert len(envs)==1 and len(result)==160
    return result


def classify(model,steady,lo,hi,n=1):
    if not steady:
        return "unstable"
    a,b,c=(Q(100-n,100),Q(100+n,100),Q(100+n,100)) if model else (Q(10,11),Q(11,10),Q(6,5))
    return "gain" if hi<a else "loss" if lo>c else "inside" if lo>a and hi<b else "open"


def close(x,y):
    assert isclose(float(x),float(y),rel_tol=2e-10,abs_tol=2e-10),(x,y)


def audit(key,collection,v):
    model=key[-1] in ("full","first")
    assert len(collection)==4
    if not all(q[0] for q in collection):
        assert v["label"]==v["joint_label"]=="invalid"
        return "invalid"
    steady=True
    new,control,ratios,gaps=[],[],[],[]
    for r,(_,t) in enumerate(collection[:3]):
        assert t["inner"]==1 and len(t["order"])==31 and all(sorted(a)==list(ARMS) for a in t["order"])
        assert t["prep"]==(None if model else "evict")
        s={a:list(map(lambda x:Q(str(x)),t["samples"][a])) for a in ARMS}
        assert all(len(row)==31 and min(row)>0 for row in s.values())
        primary=median(x/y for x,y in zip(s["new"],s["old"]))
        close(v["estimate"+str(r)],primary)
        if not r:
            continue
        x=median(a/b for a,b in zip(s["aa"],s["old"]))
        d=median(a-b for a,b in zip(s["aa"],s["old"]))
        steady=steady and (abs(x-1)<Q(1,100) if model else (Q(20,21)<=x<=Q(21,20) or abs(d)<2))
        for old in ("old","aa"):
            ratios.append(sorted(a/b for a,b in zip(s["new"],s[old])))
            gaps.append(sorted(a-b for a,b in zip(s["new"],s[old])))
        new.append(median(s["new"]))
        control.append(median(s["old"]))
    close(v["before"],median(control))
    close(v["after"],median(new))
    close(v["pct"],100*(median(median(q) for q in ratios[::2])-1))
    assert int(v["stable"])==steady
    for tag,n in (("",11),("joint_",5)):
        limits=[]
        for name,obs in (("",ratios),("d",gaps)):
            lo=min(x[n-1] for x in obs)
            hi=max(x[-n] for x in obs)
            close(v[tag+name+"lo"],lo)
            close(v[tag+name+"hi"],hi)
            limits.extend([lo,hi])
        label=classify(model,steady,*limits[:2])
        assert v[tag+"label"]==label
        if model:
            for margin in (2,5):
                assert v[tag+"band"+str(margin)]==classify(True,steady,*limits[:2],margin)
        else:
            assert int(v[tag+"plus2"])==(label=="loss" and limits[2]>2)
    return v["label"]


def main():
    assert 2560*sum(comb(31,i) for i in range(5))*20<=2**31
    raw=gather()
    data=table("unflagged_effects")
    effects={(int(t["pr"]),t["model"],int(t["index"]),t["phase"]):t for t in data}
    assert len(data)==len(effects)==160 and effects.keys()==raw.keys()
    labels={key:audit(key,trial,effects[key]) for key,trial in raw.items()}
    cases=table("unflagged_settings")
    assert len(cases)==len({(q["pr"],q["model"],q["index"]) for q in cases})==56
    for c in cases:
        a=int(c["pr"]),c["model"],int(c["index"])
        for k in ("local","full","site","first"):
            if (*a,k) in labels:
                assert c[k+"_label"]==labels[(*a,k)]
        assert int(c["eligible"])==(c["full_label"] not in ("invalid","unstable"))
    changes=table("unflagged_changes")
    assert len(changes)==8
    for t in changes:
        group=[c for c in cases if c["pr"]==t["pr"]]
        assert len(group)==int(t["settings"])
        for flag in ("loss","gain","inside","open","unstable","invalid"):
            assert int(t["full_label_"+flag])==sum(c["full_label"]==flag for c in group)
        assert int(t["eligible"])==sum(int(c["eligible"]) for c in group)
    print("Verified 56 consumer logs, 160 effects and 56 model settings",Counter(c["full_label"] for c in cases))


if __name__=="__main__":
    main()
