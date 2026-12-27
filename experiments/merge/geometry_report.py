"""Matched grid-only and vector-launch contrasts at constant inputs."""
from argparse import ArgumentParser
from collections import Counter
from math import isfinite
from pathlib import Path
import re
from statistics import median

from .build import RESULTS
from .design import read
from .framework_check import BASE,validate_manifest
from .framework_report import compare
from .fw_variant_load import validate as validate_variants
from .geometry_check import verify_nodes
from .geometry_design import ARMS,PRS,SCHEDULES,order,seed,value_seed,verify
from .graph_report import ROOT,by
from .stats import data,pair,write_csv

FAMILY=726*2*2*3*8*3


def checked(case,bag,smoke):
    head,*body,end=bag
    assert head["kind"]=="case" and head["params"]==case
    assert end["kind"]=="finish" and end["elapsed"]>0
    assert [x["kind"] for x in body]==["check"]*3+["setup"]+([] if smoke else ["time","check"]*2)
    setup=body[3]
    assert setup["same_output"] and len(setup["input_prefix"])==64
    assert set(setup["traces"])==set(SCHEDULES)
    d=verify_nodes(case,setup["traces"]["cold"],setup["traces"]["eight"])
    if case["panel"]=="common":
        assert set(setup["matched"])=={"x","ids","y"}
        assert all(re.fullmatch("[0-9a-f]{64}",v) for v in setup["matched"].values())
    else:
        assert not setup["matched"]
    seen=[]
    times={}
    for x in body:
        if x["kind"]=="time":
            phase=x["phase"]
            arms,n,prep=SCHEDULES[phase]
            assert x["calls"]==n and x["prep"]==prep and x["inner"]==1 and phase not in times
            assert set(x["samples"])==set(arms) and len(x["order"])==31
            assert all(sorted(row)==sorted(arms) for row in x["order"])
            assert all(len(z)==31 and min(z)>0 and all(isfinite(v) for v in z) for z in x["samples"].values())
            times[phase]={a:[t/n for t in samples] for a,samples in x["samples"].items()}
        if x["kind"]=="check":
            stage=x["stage"]
            seen.append(stage)
            arms=ARMS if stage=="direct" else SCHEDULES[stage.split("_")[-1]][0]
            assert x["safe"] and set(x["exact"])==set(arms) and all(x["exact"].values())
            if "after" in stage:
                assert set(x["terminal"])==set(BASE) and all(x["terminal"].values())
    assert seen[0]=="direct" and sorted(seen[1:3])==["before_cold","before_eight"]
    assert seen[3:]==["after_"+p for p in times]
    return d,setup,times


def load(folder,smoke=False,root=RESULTS):
    samples=verify()
    assert len(samples)==726
    baseline=[v for v in validate_manifest(root) if int(v["pr"]) in PRS]
    variants=validate_variants("geometry",root)
    device=set()
    for run in ((3,) if smoke else (0,1,2)):
        matches={}
        counts=Counter()
        for pr in PRS:
            raw=data(folder/f"{pr}-{run}.jsonl.gz")
            env,entry=raw[:2]
            assert env["seed"]==seed(pr,run)
            assert entry["kind"]=="change" and entry["smoke"]==smoke and entry["cudnn"]>0
            assert entry["pr"]==pr and entry["run"]==run and entry["sm_count"]>0
            assert entry["builds"]==variants and entry["baseline"]==baseline
            device.add((entry["sm_count"],entry["cudnn"]))
            expected=order(pr,run)
            assert raw[-2]["kind"]=="complete" and raw[-2]["count"]==len(expected)
            groups=by(raw[2:-2],("pr","index"))
            for i,(c,bag) in enumerate(zip(expected,groups.values(),strict=True)):
                assert all(z["pos"]==i and z["pr"]==pr and z["run"]==run and z["index"]==c["index"] for z in bag)
                assert bag[0]["input_seed"]==value_seed(c,run)
                d,s,times=checked(c,bag,smoke)
                if c["panel"]=="common":
                    key=tuple(c[k] for k in ("t","inner","k","dist"))
                    assert matches.setdefault(key,s["matched"])==s["matched"]
                    counts[key]+=1
                yield run,c,entry["sm_count"],d,s,times
        assert len(counts)==226 and set(counts.values())=={3}
        for t,w,k,l in counts:
            assert matches["f16",w,k,l]==matches["f32",w,k,l]
    assert len(device)==1


def records(run,c,sms,d,times):
    for phase,samples in times.items():
        aa=pair(samples["old"],samples["aa"])
        for a in SCHEDULES[phase][0][2:]:
            detail=dict(run=run,pr=c["pr"],index=c["index"],phase=phase,arm=a,
                        sms=sms,grid=d[a][0],block=d[a][1],aa=aa["ratio"],aadelta=aa["delta"],
                        stable=int(1/1.05<=aa["ratio"]<=1.05 or abs(aa["delta"])<2))
            for key,prefix in (("old",""),("aa","other_"),("twin","control_")):
                q=compare(samples[key],samples[a],FAMILY)
                detail.update({prefix+k:v for k,v in q.items() if k not in ("old_us","new_us") or key=="old"})
            yield detail


def collapse(c,items):
    a,b,e=sorted(items,key=lambda x:x["run"])
    assert [a["run"],b["run"],e["run"]]==[0,1,2]
    info={}
    for k in ("phase","arm","grid","block","sms"):
        info[k],={v[k] for v in items}
    stable=min(b["stable"],e["stable"])
    row=dict(**c,**info,stable=stable,ratio0=a["ratio"],ratio1=b["ratio"],ratio2=e["ratio"],
             old_us=median(v["old_us"] for v in items),new_us=median(v["new_us"] for v in items),
             ratio=median(v["ratio"] for v in items),delta=median(v["delta"] for v in items),
             control=median(v["control_ratio"] for v in items),
             control_delta=median(v["control_delta"] for v in items))
    for suffix in ("","strict_"):
        def edge(tag,func,controls=False):
            return func(v[ref+suffix+tag] for v in (b,e) for ref in (("control_",) if controls else ("","other_")))
        lo,hi=edge("lo",min),edge("hi",max)
        cl,ch=edge("lo",min,True),edge("hi",max,True)
        floor=edge("delta_lo" if not suffix else "delta",min)
        for k,value in dict(lo=lo,hi=hi,control_lo=cl,control_hi=ch,floor=floor,harm=int(stable and lo>1.2),
                            gain=int(stable and hi<1/1.1),improved=int(stable and ch<1/1.1),
                            worse=int(stable and cl>1.2),below=int(stable and hi<1.2),
                            harm2=int(stable and lo>1.2 and floor>2)).items():
            row[suffix+k]=value
    return row


def effects(rows):
    for (_,_,phase),bag in sorted(by(rows,("pr","index","phase")).items()):
        m={v["arm"]:v for v in bag}
        assert set(m)==set(SCHEDULES[phase][0][2:])
        a,b=m["new"],m["twin"]
        assert a["grid"]==b["grid"] and a["block"]==b["block"]
        choice="grid" if b["grid"]<2*b["sms"] else "twin"
        for label in (*SCHEDULES[phase][0][3:],"conditional"):
            x=m[choice] if label=="conditional" else m[label]
            out=dict(**x,policy=label,original=a["ratio"],original_grid=b["grid"],original_block=b["block"],
                     new_harm=a["harm"],new_gain=a["gain"],original_harm2=a["harm2"],twin_ratio=b["ratio"],
                     agree=int(a["harm"]==b["harm"] and a["gain"]==b["gain"]),
                     small=int(b["grid"]<2*b["sms"]),changed=int(x["grid"]!=b["grid"]),
                     block_changed=int(x["block"]!=b["block"]),gap=x["ratio"]-b["ratio"])
            for s in ("","strict_"):
                loss=a[s+"harm"] and b[s+"harm"]
                out[s+"at_risk"]=int(loss)
                out[s+"rescue"]=int(loss and x[s+"improved"] and x[s+"below"])
                out[s+"new_losses"]=int(x[s+"harm"] and not b[s+"harm"])
                out[s+"sacrificed"]=int(b[s+"gain"] and not x[s+"gain"])
                out[s+"retained"]=int(b[s+"gain"] and x[s+"gain"])
                out[s+"traded"]=int(b[s+"gain"] and x[s+"harm"])
            yield out


def totals(items):
    for (p,phase,policy,subset),seq in sorted(by(items,("pr","phase","policy","panel")).items()):
        for label,bag in [("all",seq)]+[(f"{key}={v}",bag) for key in ("vec","small","mode","dist","t","fixed")
                                      for (v,),bag in sorted(by(seq,(key,)).items())]:
            if not bag:
                continue
            fields=("new_harm","new_gain","stable","agree","changed","block_changed","harm","gain","improved","worse",
                    "at_risk","rescue","sacrificed","retained","traded","new_losses","strict_at_risk","strict_rescue",
                    "strict_new_losses","harm2","original_harm2")
            yield dict(pr=p,phase=phase,policy=policy,panel=subset,subset=label,n=len(bag),
                       **{k:sum(x[k] for x in bag) for k in fields},
                       median_factor=median(x["control"] for x in bag),
                       median_delta=median(x["control_delta"] for x in bag))


def main(root=RESULTS,dest=ROOT):
    samples={}
    results=[]
    layouts=[]
    for r,c,sms,d,s,t in load(root/"geometry",False,root):
        assert samples.setdefault((c["pr"],c["index"]),c)==c
        results.extend(records(r,c,sms,d,t))
        for a in ARMS:
            g,b,k,h=d[a]
            layouts.append(dict(pr=c["pr"],index=c["index"],run=r,arm=a,grid=g,block=b,kernel=k,shared=h,
                                input_prefix=s["input_prefix"],**s["matched"]))
    combined=[collapse(samples[p,j],bag) for (p,j,_,_),bag in sorted(by(results,("pr","index","phase","arm")).items())]
    rows=list(effects(combined))
    counts=list(totals(rows))
    for name,items in dict(layouts=layouts,runs=results,cases=combined,effects=rows,summary=counts).items():
        write_csv(dest/f"geometry_{name}.csv",items)
    for x in counts:
        if x["phase"]=="cold" and x["subset"]=="all" and x["policy"]=="grid":
            print(x)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--smoke",type=Path)
    a=p.parse_args()
    if a.smoke:
        print("preflight records",sum(1 for _ in load(a.smoke,True)))
    else:
        main()
