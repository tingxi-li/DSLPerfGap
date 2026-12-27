"""Standard-library audit of LightLLM matched calls, timer readouts and interventions."""
from collections import Counter,defaultdict
import csv
from fractions import Fraction as F
import gzip
from hashlib import sha256
from itertools import groupby
import json
from math import comb,isclose
from pathlib import Path
from random import Random
from statistics import median

ROOT=Path(__file__).resolve().parent
RESULTS=ROOT/"results"
ARMS=["old","aa","new","pool","bound","g_old","g_aa","g_new"]
CONDITIONS=["wall","write","event","lead"]
MODES=CONDITIONS+["return","write_return"]
TESTS={"new":("new","old","aa"),"pool":("pool","old","aa"),"bound":("bound","old","aa"),
       "graph":("g_new","g_old","g_aa"),"buffers":("pool","new"),"prepare":("bound","pool")}


def load(name,folder=ROOT):
    with (folder/(name+".csv")).open(newline="") as f:
        return list(csv.DictReader(f))


def table(name):
    return load("light_clock_"+name,RESULTS/"tables")


def equal(a,b):
    assert isclose(float(a),float(b),rel_tol=1e-10,abs_tol=1e-10),(a,b)


def check_setup(p,params,setup):
    z=setup["nodes"]
    by={k:Counter(json.dumps(v,sort_keys=True) for v in values) for k,values in z.items()}
    assert by["old"]==by["aa"] and by["new"]==by["pool"]==by["bound"]
    assert sum(x["kind"]==0 for x in z["old"])==(3 if p==1675 else 4)
    assert len(z["new"])==2
    b,v=params["rows"],params["vocab"]
    meta=setup["binding"]
    n=-(-v//(256 if p==1675 else 2048))
    shape=([n,-(-b//8),1] if p==1675 else [b,n,1])
    assert meta["match"] and [t["grid"] for t in meta["calls"]]==[shape,[b,1,1]]
    assert sorted(x["grid"] for x in z["new"])==sorted([shape,[b,1,1]])
    assert all(x["status"]==0 and x["block"]==[128,1,1] for x in z["new"])
    slots=[[x["slot"] for x in t["fields"] if isinstance(x,dict)] for t in meta["calls"]]
    assert slots==[[0,1,2,3],list(range(2 if p==1675 else 1,6))]
    dtypes=["float32","int32","float32","int64"] if p==1675 else ["float32","float32","int32","int64","float32"]
    assert [x["dtype"] for x in meta["buffers"]]==["torch."+s for s in dtypes]
    assert [x["shape"] for x in meta["buffers"]]==[[b,n]]*(len(dtypes)-2)+[[b],[b]]
    assert [x["shape"] for x in meta["args"]]==[[b,v]]*(2 if p==1675 else 1)


def gather():
    panels=load("light_grid")
    links=load("light_sources")
    records=defaultdict(dict)
    environments=set()
    for p in (1675,1676):
        for r in range(4):
            directory=ROOT/"attempts/light_clock_preflight" if r==3 else RESULTS/"light_clock"
            with gzip.open(directory/f"{p}-{r}.jsonl.gz","rt") as f:
                raw=list(map(json.loads,f))
            env,h=raw[:2]
            assert env["kind"]=="env" and raw[-1]["kind"]=="done" and raw[-2]["kind"]=="complete"
            assert all(x["hw"]["other"]==0 for x in raw if "hw" in x)
            environments.add(tuple(str(env[k]) for k in ("gpu","packages","driver","nvcc","cuda")))
            for name,digest in env["digest"].items():
                files=[ROOT/name,ROOT.parent/"pilot"/name,*(ROOT/"provenance").glob("*/"+name)]
                assert any(x.is_file() and sha256(x.read_bytes()).hexdigest()==digest for x in files),name
            menu=[t for t in panels if t["pr"]==str(p)]
            seed=109071643+100031*p+127*r
            Random(seed).shuffle(menu)
            assert env["seed"]==seed and h["inputs"]==604197+100000*p+12311*r
            assert h["sources"]==[t for t in links if t["pr"]==str(p)] and h["scratch"]==268435456
            assert h["indices"]==[int(x["index"]) for x in menu]
            assert (h["pr"],h["run"],h["smoke"])==(p,r,r==3)
            failures=[]
            for spec,(j,group) in zip(menu,groupby(raw[2:-2],key=lambda z:z["pos"]),strict=True):
                z=list(group)
                i=int(spec["index"])
                assert all((t["index"],t["pr"],t["run"])==(i,p,r) for t in z)
                assert j==h["indices"].index(i) and z[0]["kind"]=="open" and z[-1]["kind"]=="close"
                assert {k:str(v) for k,v in z[0]["case"].items()}==spec
                check_setup(p,json.loads(spec["params"]),z[1])
                tests=[x for x in z if x["kind"]=="check"]
                for test in tests:
                    q=test["arms"]
                    assert set(q)==set(ARMS)
                    for a,v in q.items():
                        if v["valid"]:
                            if p==1675:
                                assert all(v["exact"])
                            else:
                                assert v["ids"] and v["logprob_error"]>=0
                    assert test["valid"]==(test["intact"] and all(y["valid"] and y["finite"] for y in q.values()))
                assert tests[0]["stage"]=="before"
                if tests[0]["valid"]:
                    assert len(tests)==2 and tests[1]["stage"]==("changed" if r==3 else "after")
                valid=all(x["valid"] for x in tests)
                assert z[-1]["valid"]==valid and (valid or r!=3)
                if not valid:
                    failures.append(i)
                samples=[x for x in z if x["kind"]=="time"]
                assert len(samples)==int(tests[0]["valid"] and r!=3)
                if samples:
                    t=samples[0]
                    rng=Random(seed+21131431+239*i)
                    expected=[[[k,rng.sample(ARMS,8)] for k in rng.sample(CONDITIONS,4)] for _ in range(31)]
                    assert t["order"]==expected and t["cycles"]==3645000 and t["wall_s"]>0
                    assert set(t["pending"])==set(ARMS) and all(len(x)==31 for x in t["pending"].values())
                    assert set(t["samples"])==set(MODES)
                    for v in t["samples"].values():
                        assert set(v)==set(ARMS) and all(len(x)==31 and min(x)>0 for x in v.values())
                    for k in ARMS:
                        for a,b in (("wall","return"),("write","write_return")):
                            assert all(x>y for x,y in zip(t["samples"][a][k],t["samples"][b][k]))
                records[p,i][r]=(valid,samples[0] if samples else None)
            assert failures==raw[-2]["failures"]
    assert len(records)==141 and len(environments)==1
    return records


def effect(z,m,name,runs):
    if not all(v[0] for v in runs.values()):
        assert z["label"]==z["joint_label"]=="invalid"
        return "invalid","invalid"
    target,*baseline=TESTS[name]
    control=("g_aa","g_old") if name=="graph" else ("aa","old")
    stable=True
    late=0
    ratios=[]
    gaps=[]
    for r in range(3):
        t=runs[r][1]
        raw={k:[int(round(x*1e6)) for x in values] for k,values in t["samples"][m].items()}
        y=raw[target]
        equal(z["ratio"+str(r)],median(F(a,b) for a,b in zip(y,raw[baseline[0]])))
        if not r:
            continue
        if m=="lead":
            late+=sum(not v for xs in t["pending"].values() for v in xs)
        a,b=map(raw.get,control)
        aa=median(F(v,u) for v,u in zip(a,b))
        gap=median(v-u for v,u in zip(a,b))
        stable=stable and (F(20,21)<=aa<=F(21,20) or abs(gap)<2_000_000)
        for base in baseline:
            ratios.append(sorted(F(v,u) for v,u in zip(y,raw[base])))
            gaps.append(sorted(F(v-u,1_000_000) for v,u in zip(y,raw[base])))
    assert int(z["late"])==late and int(z["stable"])==stable
    equal(z["ratio"],median(median(v) for v in ratios[::len(baseline)]))
    equal(z["gap"],median(median(v) for v in gaps[::len(baseline)]))
    final=[]
    for tag,rank in (("",11),("joint_",3)):
        a,b=(min(x[rank-1] for x in ratios),max(x[-rank] for x in ratios))
        c,d=(min(x[rank-1] for x in gaps),max(x[-rank] for x in gaps))
        for key,v in zip(("lo","hi","dlo","dhi"),(a,b,c,d)):
            equal(z[tag+key],v)
        if late or not stable:
            label="late" if late else "unstable"
        elif len(baseline)==1:
            label="gain" if b<F(19,20) and d<-2 else "loss" if a>F(21,20) and c>2 else "open"
        else:
            label=("gain" if b<F(10,11) else "loss" if a>F(6,5)
                   else "inside" if F(10,11)<a and b<F(11,10) else "open")
        assert z[tag+"label"]==label and int(z[tag+"plus2"])==(label=="loss" and c>2)
        final.append(label)
    return final


def main():
    assert 141*36*16*sum(comb(31,n) for n in range(3))*20<=2**31
    raw=gather()
    effects=table("effects")
    assert len(effects)==5076
    labels={}
    for z in effects:
        k=int(z["pr"]),int(z["index"])
        labels[k,z["clock"],z["test"]]=effect(z,z["clock"],z["test"],raw[k])
    assert len(labels)==5076
    prior={(x["pr"],x["index"]):x for x in load("light_inputs",RESULTS/"tables") if x["phase"]=="eager"}
    cases=table("menu")
    assert len(cases)==141
    for x in cases:
        k=int(x["pr"]),int(x["index"])
        t=prior[x["pr"],x["index"]]
        assert x["prior"]==t["status"]
        flagged=t["status"]=="loss" and t["source"]!="public"
        reverse=labels[k,"wall","graph"][0]=="gain" and labels[k,"wall","new"][0]=="loss"
        assert (int(x["flagged"]),int(x["reversed"]),int(x["repeated"]))==(flagged,reverse,flagged and reverse)
        for m in MODES:
            for name in TESTS:
                tag=m+"_"+name
                assert tuple(labels[k,m,name])==(x[tag],x[tag+"_joint"])
    summaries=table("summary")
    assert len(summaries)==432
    for x in summaries:
        rows=[q for q in cases if q["pr"]==x["pr"] and (x["sample"]=="all" or q[x["sample"]]=="1")]
        assert int(x["n"])==len(rows)
        for prefix,suffix in (("",""),("joint_","_joint")):
            counts=Counter(q[x["mode"]+"_"+x["test"]+suffix] for q in rows)
            for name in ("gain","loss","inside","open","unstable","invalid","late"):
                assert int(x[prefix+name])==counts[name]
    print("Verified 8 complete launch-control logs and 5,076 contrasts in 141 settings")
    print("Graph gains with ordinary losses",sum(int(x["reversed"]) for x in cases))


if __name__=="__main__":
    main()
