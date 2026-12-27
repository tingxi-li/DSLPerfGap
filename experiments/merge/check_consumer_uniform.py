"""Check the all-input directional test from raw request and batch timings. Python standard library."""
import csv
from collections import Counter,defaultdict
from decimal import Decimal
from fractions import Fraction as F
from functools import lru_cache
import gzip
import json
from math import isclose
from pathlib import Path
from statistics import median

ROOT=Path(__file__).resolve().parent/"results"
TABLE=ROOT/"tables"
STAGES=("all_medians","uniform","every_block")
DECISIONS=("loss","gain")
SCORES={15:15,21:20,31:27}


def read(name):
    with (TABLE/(name+".csv")).open(newline="",encoding="utf8") as src:
        return list(csv.DictReader(src))


def rows(folder,name,r):
    path=ROOT/folder/(name+"-"+str(r)+".jsonl.gz")
    with gzip.open(path,"rt") as src:
        for line in src:
            if '"kind":"time"' in line:
                t=json.loads(line,parse_float=Decimal)
                if t["kind"]=="time":
                    yield t


def blocks(settings):
    # Look up each study's files from the ledger rather than the timing parser.
    cases={v["case"]:v for v in read("later_transfer_cases") if v["rule"]=="primary"}
    grouped=defaultdict(list)
    prompts=defaultdict(dict)
    for x in settings:
        p,m,s=x["pr"],x["model"],x["setting"]
        if p in ("46170","11053","122970"):
            q=cases[s]
            assert q["pr"]==p and m==q["model"]
            loc=q["study"],q["key"],q["forward"],q["prefix"]
        elif p in ("40941","45312","78409"):
            loc="warper",m,"model",p+"_"
        elif p=="72225":
            loc="bias_full",m,"full",""
        elif p=="38602":
            loc="coat",m,"model","together-"
        else:
            if p=="77098":
                loc="rms_model",m,"model","norm_"
                item=next(v for v in read("rms_model_cells") if v["model"]==m and
                          v["phase"]=="model" and v["contrast"]=="all" and
                          "{context} batch={batch} n={prompt} prefix={prefix} bf16".format_map(v)==s)
            else:
                loc="unflagged",p+"-"+m,"full",""
                item=next(v for v in read("unflagged_settings") if (v["pr"],v["model"])==(p,m) and
                          "{context} batch={batch} n={length} {dtype}".format_map(v)==s)
            prompts[p,m][int(item["index"])]=s
        grouped[p,m,*loc].append(s)
    for (p,m,dir_,name,phase,prefix),planned in grouped.items():
        for r in (1,2):
            for t in rows(dir_,name,r):
                if t["phase"]!=phase:
                    continue
                assert t["run"]==r and t["inner"]==1,(dir_,name,r,t["phase"],t.get("inner"))
                req=t.get("request",t.get("doc",0))
                if dir_=="warper":
                    if prefix+"new" not in t["samples"]:
                        continue
                    s="{context} batch={batch} prefix={prefix} k={k}".format_map(t)
                elif dir_=="coat":
                    s="{dtype} batch={batch} together".format_map(t)
                elif dir_=="bias_full":
                    if t["panel"]!="scope":
                        continue
                    s="{dtype} batch={batch}".format_map(t)
                elif dir_=="zoo_replay":
                    s,=[a for a in planned if int(cases[a]["batch"])==int(t["batch"]) and
                            int(cases[a]["size"])==int(t["size"])]
                elif dir_ in ("rms_model","unflagged"):
                    s=prompts[p,m][t["index"]]
                    req=0
                else:
                    s,=[a for a in planned if int(cases[a]["index"])==int(t["index"])]
                assert s in planned
                for base in ("old","aa"):
                    old=t["samples"][prefix+base]
                    new=t["samples"][prefix+"new"]
                    assert min(old)>0 and min(new)>0
                    yield (p,m,s,str(r),str(req),base),[F(y)/F(x) for x,y in zip(old,new,strict=True)]


@lru_cache(maxsize=None)
def pvalue(n,c):
    # Successively add probabilities for zero through n-c unfavorable signs.
    mass=F(1,2**n)
    total=mass
    for j in range(1,n-c+1):
        mass*=F(n-j+1,j)
        total+=mass
    return total


def pieces(plans,records):
    pool={(q["pr"],q["model"],q["setting"],q["run"],q["request"],q["base"]):q for q in records}
    assert len(pool)==len(records)
    for n,c in SCORES.items():
        assert 24960*pvalue(n,c)<=1<24960*pvalue(n,c-1)
    collected=defaultdict(list)
    for key,u in blocks(plans):
        t=pool.pop(key)
        n=len(u)
        assert int(t["n"])==n and int(t["need"])==SCORES[n]
        center=median(u)
        assert center==F(int(t["num"]),int(t["den"])) and float(center)==float(t["middle"])
        z=dict(n=n,base=key[-1],run=key[3],center=center,request=key[-2])
        for k,c in (("loss",sum(q>F(101,100) for q in u)),("gain",sum(q<F(99,100) for q in u))):
            assert c==int(t[k])
            z[k]=c
            z[k+"_tail"]=pvalue(n,c)
            assert float(pvalue(n,c))==float(t[k+"_tail"])
        collected[key[:3]].append(z)
    assert not pool
    return collected


def settings(plans,components,cases):
    primary={(d["pr"],d["model"],d["setting"]):d for d in plans}
    assert len(primary)==len(plans)==len(cases)
    counts=defaultdict(Counter)
    for record in cases:
        p=record["pr"]
        key=p,record["model"],record["setting"]
        name=primary.pop(key)
        assert all(record[k]==name[k] for k in ("status","ratio","eligible"))
        x=counts[p]
        status=name["status"]
        x[status]+=1
        obs=components.pop(key,[])
        planned={"11053":28,"46170":28,"122970":12,"40941":36,"45312":36,"78409":36,
                 "72225":36,"38602":36}.get(p,4)
        assert planned==int(record["scheduled"])
        assert len(obs)==int(record["components"])<=planned
        if len(obs)<planned:
            assert status=="invalid"
            continue
        assert len({(t["request"],t["run"]) for t in obs})==planned//2
        if name["eligible"]=="1":
            estimates=[median(t["center"] for t in obs if t["run"]==r and t["base"]=="old") for r in ("1","2")]
            assert isclose(float(name["ratio"]),sum(estimates)/2,rel_tol=1e-10)
        for side in DECISIONS:
            worst=max(z[side+"_tail"] for z in obs)
            assert float(record[side+"_p"])==float(worst)
            q=[all(2*z[side]>z["n"] for z in obs),worst*24960<=1,
               all(z[side]==z["n"] for z in obs)]
            for stage,success in zip(STAGES,q,strict=True):
                k=side+"_"+stage
                assert int(record[k])==int(status==side and success),(key,k,record[k],status,success)
                x[k]+=int(record[k])
            if status==side:
                expected="consistent" if q[1] else "signs" if q[0] else "median"
                assert record["reason"]==expected
    assert not primary and not components
    return counts


def main():
    plans=read("consumer_settings")
    assert len(plans)==624
    obs=pieces(plans,read("consumer_uniform_signs"))
    counts=settings(plans,obs,read("consumer_uniform_settings"))
    studies={v["pr"]:v["study"] for v in read("consumer_changes")}
    assert len(studies)==len(counts)==17
    for v in read("consumer_uniform_changes"):
        assert all(int(v[k])==n for k,n in counts[v["pr"]].items())
    for v in read("consumer_uniform_panels"):
        sub=[c for pr,c in counts.items() if v["group"]=="all" or
             (v["group"]=="original")== (studies[pr]=="original")]
        assert len(sub)==int(v["prs"])
        for suffix in ("","_all_medians","_uniform","_every_block"):
            for direction in DECISIONS:
                a=direction+suffix
                assert sum(c[a] for c in sub)==int(v[a])
                assert sum(c[a]>0 for c in sub)==int(v[a+"_prs"])
            assert sum(min(c["loss"+suffix],c["gain"+suffix])>0 for c in sub)==int(v["both"+suffix+"_prs"])
    print("Verified the fixed-input counts and joint directions for all 624 planned settings directly from raw blocks")


if __name__=="__main__":
    main()
