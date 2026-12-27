"""Audit both RMSNorm consumers from the raw logs with Python's standard library."""
from collections import Counter,defaultdict
import csv
from fractions import Fraction as F
import gzip
from hashlib import sha256
import json
from math import comb,isclose
from pathlib import Path
from random import Random
from statistics import median

HERE=Path(__file__).resolve().parent
DATA=HERE/"results"
CASES=((1,63,0),(1,64,0),(1,65,0),(1,512,0),(2,512,0),(1,512,511),(2,512,511),(16,512,511))
MODELS=dict(tiny=(45,32000),smol17=(49,49152))
COMPUTE=("one","sequence","model")
ARMS={"old","aa","old1","aa1","new","first","new1","first1","four","split"}
COMPARE=dict(all="new",first="first",shift_all="new1",shift_first="first1",
             four="four",split="split",parent_layout="old1")


def read(p):
    with p.open(newline="") as f:
        return list(csv.DictReader(f))


def table(name,key):
    seq=read(DATA/"tables"/("rms_model_"+name+".csv"))
    out={tuple(row[k] for k in key.split()):row for row in seq}
    assert len(out)==len(seq)
    return out


def close(a,b):
    assert isclose(float(a),float(b),rel_tol=1e-12,abs_tol=1e-12),(a,b)


def passed(x):
    return int(x["finite"] and x["rel"]<=.005 and x["top1"])


def file_matches(n,h):
    return any(p.is_file() and sha256(p.read_bytes()).hexdigest()==h for p in
               (HERE/n,HERE.parent/"pilot"/n,*(HERE/"provenance").glob("*/"+n)))


def counts(t,a,p):
    n=1 if p=="one" else t["sites"]
    if a in ("old","aa","old1","aa1"):
        return Counter(old=n)
    computed=int(a.startswith("first")) or n
    kind="split" if a in ("first1","new1","split") else "v4" if a=="four" or t["rows"]>64 else "v8"
    return Counter({kind:computed,"old":n-computed})+Counter()


def graphs(t,series,refs):
    signatures={}
    assert len({q["activations"] for q in series.values()})==1
    for p in COMPUTE:
        g=series[p]
        assert set(g["nodes"])==set(g["verified"])==(ARMS-{"first","first1"} if p=="one" else ARMS)
        assert len({q["other"] for q in g["nodes"].values()})==1
        for a,node in g["nodes"].items():
            code=[]
            hist=Counter()
            for item in node["kernels"]:
                n=item["kernel"]
                assert item["kind"]==item["status"]==0 and min(item["grid"]+item["block"])>0
                code.append([0,n,item["block"],item["shared"],item["grid"]])
                if "cuApplyRMSNorm_" in n: hist["old"]+=1
                elif "vectorized_rms_norm_kernel" in n:
                    choice,=[str(z) for z in (4,8) if "fLi"+str(z)+"E" in n]
                    hist["v"+choice]+=1
                elif "RowwiseMomentsCUDAKernel" in n: hist["split"]+=1
                else:
                    assert "RMSNormForwardCUDAKernel" in n
                    hist["apply"]+=1
            assert hist.pop("apply",0)==hist["split"]
            assert hist==counts(t,a,p)==node["hist"]
            assert node["count"]==len(code)+node["rest"]
            assert node["rest"]>100 if p=="model" else node["rest"]==0
            tag=sha256(json.dumps(sorted(code)).encode()).hexdigest()
            assert tag==node["rms"]
            if p!="one":
                assert signatures.setdefault(a,tag)==tag
            if p=="model":
                assert g["verified"][a]==refs[a]["digest"]
            else:
                assert all(0<=g["verified"][a][z]<=1 for z in ("a","y"))


def timed(x,y):
    pairs=list(zip(x,y,strict=True))
    assert len(pairs)==31 and min(x+y)>0
    ratios=sorted(b/a for a,b in pairs)
    gaps=sorted(b-a for a,b in pairs)
    out=dict(before=median(x),after=median(y),ratio=ratios[15],delta=gaps[15],
             num=ratios[15].numerator,den=ratios[15].denominator)
    for k,j in zip(("lo","hi","low","high"),(10,20,3,27)):
        out[k],out["d"+k]=ratios[j],gaps[j]
    return out


def verify_time(time,p,run):
    assert time["inner"]==1 and time["prep"]=="evict" and time["wall_s"]>0
    samples={a.removeprefix("norm_"):[F(str(v)) for v in seq] for a,seq in time["samples"].items()}
    assert set(samples)==(ARMS-{"first","first1"} if p=="one" else ARMS)
    assert len(time["order"])==31 and all(sorted(seq)==sorted(time["samples"]) for seq in time["order"])
    records={}
    for c,a in COMPARE.items():
        if a not in samples: continue
        suffix="1" if c.startswith("shift_") else ""
        old,aa="old"+suffix,"aa"+suffix
        check=timed(samples[old],samples[aa])
        h=check["ratio"]
        stable=abs(1-h)<F(1,100) if p=="model" else (F(20,21)<=h<=F(21,20) or abs(check["delta"])<2)
        e=run(c)
        assert (e["arm"],e["ref"],e["duplicate"],e["stable"])==(a,old,aa,str(int(stable)))
        close(e["control_ratio"],h)
        close(e["control_delta"],check["delta"])
        points=[]
        for what,base in (("main",old),("copy",aa)):
            point=timed(samples[base],samples[a])
            for k,v in point.items():
                close(e[what+"_"+k],v)
            points.append(point)
        records[c]=(points,stable,h)
    return records


def classify(l,h,p,valid,stable):
    if not valid: return "invalid"
    if not stable: return "unstable"
    lower,upper,limit=(F(99,100),F(101,100),F(101,100)) if p=="model" else (F(10,11),F(11,10),F(6,5))
    if h<lower: return "gain"
    if l>limit: return "loss"
    return "inside" if lower<l<=h<upper else "open"


def cell(t,p,c,entry,refs,readings):
    suffix="1" if c.startswith("shift_") else ""
    a,old,aa=COMPARE[c],"old"+suffix,"aa"+suffix
    assert (entry["arm"],entry["ref"])==(a,old)
    group=[[refs[r][name] for name in (a,old,aa)] for r in range(4)]
    related=sum(group,[])
    for r,name in enumerate(("logit0","logit1","logit2","pre_logit")):
        assert int(entry[name])==all(passed(v["old"]) for v in group[r])
    ok=all(passed(v["old"]) for v in related)
    valid=ok or p!="model"
    for k in ("top1","strict","equal"):
        assert int(entry["exact" if k=="equal" else k])==all(v["old"][k] for v in related)
    assert int(entry["stock"])==all(passed(v["stock"]) for v in related)
    assert int(entry["logit_ok"])==ok and int(entry["valid"])==valid
    close(entry["worst"],max(v["old"]["rel"] for v in related))
    close(entry["max_stock"],max(v["stock"]["rel"] for v in related))
    for k in ("old","v4","v8","split"):
        assert int(entry["calls_"+k])==counts(t,a,p)[k]
    stable=all(readings[r][p][c][1] for r in (1,2))
    assert int(entry["stable"])==stable
    for r in range(3):
        close(entry["control"+str(r)],readings[r][p][c][2])
    confirm=[readings[r][p][c][0] for r in (1,2)]
    for tag,x,y in (("","lo","hi"),("joint_","low","high")):
        lo=min(q[x] for pair in confirm for q in pair)
        hi=max(q[y] for pair in confirm for q in pair)
        assert entry[tag+"label"]==classify(lo,hi,p,valid,stable)
        if valid:
            close(entry[x],lo)
            close(entry[y],hi)
        else:
            assert entry[x]==entry[y]==""
    for field in ("before","after","ratio","delta"):
        if valid: close(entry[field],median(q[0][field] for q in confirm))
        else: assert entry[field]==""
    if valid: close(entry["pct"],(float(entry["ratio"])-1)*100)
    else: assert entry["pct"]==""


def main():
    size=16*3*8*2*2*2*2
    assert 20*size*sum(comb(31,i) for i in range(4))<=2**31<20*size*sum(comb(31,i) for i in range(5))
    admissions=read(DATA/"tables/balanced_changes.csv")
    extra=[v for v in admissions if v["rule"]=="loss" and int(v["edited_loss"]) and not int(v["held_loss"])]
    assert {(v["pr"],v["design"],int(v["budget"])) for v in extra}=={
        ("77098",a,b) for a in ("held","half","edited") for b in (2,4,8,16)} and len(extra)==12
    docs=read(HERE/"warper_documents.csv")
    assets=read(HERE/"warper_assets.csv")
    sources=read(HERE/"warper_sources.csv")
    builds=[v for v in read(DATA/"framework_builds.csv") if v["pr"]=="77098"]
    controls=read(DATA/"unit_dispatch_builds.csv")
    log=table("logits","model index run arm")
    pairs=table("runs","model index run phase contrast")
    cells=table("cells","model index phase contrast")
    totals=table("totals","model phase contrast")
    assert tuple(map(len,(log,pairs,cells,totals)))==(640,912,304,57)
    refs=defaultdict(dict)
    readings=defaultdict(dict)
    tags=defaultdict(set)
    cases={}
    for model,(sites,vocab) in MODELS.items():
        selected=set()
        for r in range(4):
            path=(DATA/"rms_model" if r<3 else HERE/"attempts/rms_model_preflight")/f"{model}-{r}.jsonl.gz"
            with gzip.open(path,"rt") as f:
                header,meta,*raw,end,done=[json.loads(line) for line in f]
            assert end["kind"]=="complete" and end["count"]==8 and done["kind"]=="done"
            assert all(v["hw"]["other"]==0 for v in [header,*raw,end,done] if "hw" in v)
            assert all(file_matches(n,h) for n,h in header["digest"].items())
            assert meta["model"]==model and meta["run"]==r and meta["smoke"]==(r==3)
            assert meta["builds"]==builds and meta["controls"]==controls and meta["source"]==sources
            assert meta["dtype"]=="torch.bfloat16" and meta["epsilon"]==1.e-5
            assert [{k:str(v) for k,v in x.items()} for x in meta["weights"]]==[v for v in assets if v["model"]==model]
            batch=[v for v in docs if v["model"]==model and int(v["run"])==r]
            batch.sort(key=lambda v:(int(v["group"])%3,int(v["slot"]),(int(v["group"])//3-r)%3))
            doc_ids={v["document"] for v in batch[:16]}
            assert len(doc_ids)==16 and doc_ids.isdisjoint(selected)
            selected.update(doc_ids)
            assert header["seed"]==51792380+10909*(model=="tiny")+8527*r
            indexes=list(range(8))
            Random(header["seed"]+43).shuffle(indexes)
            assert [z["index"] for z in meta["cases"]]==indexes
            assert len(raw)==8*(15 if r==3 else 18)
            seen={}
            for j,i in enumerate(indexes):
                n,tokens,cache=CASES[i]
                m=n*(tokens-cache)
                t=dict(model=model,index=i,context="decode" if cache else "prefill",batch=n,prompt=tokens,prefix=cache,
                       rows=m,width=2048,vocab=vocab,sites=sites,native="v4" if m>64 else "v8")
                key=(model,str(i))
                assert cases.setdefault(key,t)==t==meta["cases"][j]
                seq=[x for x in raw if x["pos"]==j]
                assert all((v["run"],v["model"],v["index"])==(r,model,i) for v in seq)
                assert Counter(v["kind"] for v in seq)==Counter(case=1,reference=10,graphs=3,finish=1,time=3*(r!=3))
                start=seq[0]
                assert start["params"]==t and start["documents"]==batch[:n] and start["alignment"]==[[0,2]]*sites
                assert seq[-1]["valid"] and seq[-1]["seconds"]>0
                info=start["inputs"]["0"]
                assert all(len(v)==64 for v in info.values())
                assert (info["cache"]!=sha256(b"").hexdigest())==bool(cache)
                assert seen.setdefault((n,tokens),info["ids"])==info["ids"]
                tags[key].add(info["ids"])
                group={q["arm"]:q for q in seq if q["kind"]=="reference"}
                assert set(group)==ARMS
                for a,q in group.items():
                    e=log.pop((*key,str(r),a))
                    assert all(e[k]==str(v) for k,v in t.items())
                    assert q["old"]==q["shifted"] and len(q["local"])==sites
                    assert all(0<=v[k]<=1 for v in q["local"] for k in ("a","y"))
                    for side in ("old","stock"):
                        values=q[side]
                        assert values["finite"] and min(values["peak"],values["rel"])>=0
                        assert int(e[side+"_pass"])==passed(values)
                        assert all(e[side+"_"+k]==str(v) for k,v in values.items())
                    if a in ("old","aa","old1","aa1"):
                        assert q["old"]["equal"] and q["digest"]==group["old"]["digest"]
                assert group["new1"]["digest"]==group["split"]["digest"]
                if m>64: assert group["new"]["digest"]==group["four"]["digest"]
                refs[key][r]=group
                graphs(t,{q["phase"]:q for q in seq if q["kind"]=="graphs"},group)
                times={}
                for q in seq:
                    if q["kind"]!="time": continue
                    p=q["phase"]
                    times[p]=verify_time(q,p,lambda c:pairs.pop((*key,str(r),p,c)))
                if r<3:
                    assert set(times)==set(COMPUTE)
                    readings[key][r]=times
    assert not log and not pairs and len(cases)==16 and all(len(v)==4 for v in tags.values())
    groups=defaultdict(list)
    for key,t in cases.items():
        for p in COMPUTE:
            for c in readings[key][0][p]:
                point=cells.pop((*key,p,c))
                assert all(point[k]==str(v) for k,v in t.items())
                cell(t,p,c,point,refs[key],readings[key])
                for which in (key[0],"all"):
                    groups[which,p,c].append(point)
    assert not cells and set(groups)==set(totals)
    for key,points in groups.items():
        e=totals[key]
        assert int(e["settings"])==len(points)
        for k in ("valid","exact","strict","top1","stock","logit_ok","calls_old","calls_v4","calls_v8","calls_split"):
            assert int(e[k])==sum(int(q[k]) for q in points)
        for label in ("gain","loss","open","inside","unstable","invalid"):
            for prefix in ("","joint_"):
                assert int(e[prefix+label])==sum(q[prefix+"label"]==label for q in points)
    print("Verified 8 raw logs, 640 logit records, 912 timing contrasts, 304 decisions, 57 aggregates")
    for c in ("all","first","shift_all","split"):
        e=totals["all","model",c]
        print(c,*(k+"="+e[k] for k in ("valid","gain","loss","invalid","unstable")))


if __name__=="__main__":
    main()
