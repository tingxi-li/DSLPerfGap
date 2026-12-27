"""Post-hoc reconstruction from raw samples and captured device code paths."""
from argparse import ArgumentParser
from collections import Counter
from math import isfinite
from pathlib import Path
from statistics import median
import re

from .build import RESULTS
from .framework_check import BASE,check_result,validate_manifest
from .framework_report import compare
from .fw_dispatch_build import PRS,manifest
from .fw_dispatch_design import ARMS,PHASES,order,seed,value_seed,verify
from .fw_dispatch_nodes import inspect
from .geometry_report import collapse
from .graph_report import ROOT,by
from .stats import data,pair,write_csv

FAMILY=1000*2*2*9*3*3


def checked(c,bag,entry,smoke):
    head,dc,gc,setup,*body,end=bag
    p=c["pr"]
    arms=ARMS[p]
    assert head["kind"]=="case" and head["params"]==c and end["kind"]=="finish"
    assert setup["kind"]=="setup" and 0<setup["elapsed"]<=end["elapsed"]
    traces=setup["traces"]
    d=inspect(c,traces,entry["sm_count"],entry["threads"])
    assert setup["routes"]==d and setup["same_address"]
    for k in ("digest","input_prefix"):
        assert re.fullmatch("[0-9a-f]{64}",setup[k])
    quality=dict(valid=1,ordinary=1,distribution=1,twin=1,aa=1,intact=1)
    def check(item,label,terminal=False):
        assert item["kind"]=="check" and item["stage"]==label
        assert set(item["quality"])==set(arms)
        assert set(item["terminal"])==(set(BASE) if terminal else set())
        ok=True
        for group in ("quality","terminal"):
            q=item[group]
            ok=check_result(c,q,traces) and ok
            for v in q.values():
                quality["ordinary"]&=int(v["conventional"])
                quality["distribution"]&=int(v["checks"]["y"].get("distribution",True))
        for k in ("twin","aa","intact"):
            quality[k]&=int(item[k])
            ok=ok and item[k]
        assert ok==item["valid"]
        quality["valid"]&=int(ok)
    check(dc,"direct")
    check(gc,"graph")
    times={}
    if not smoke and quality["valid"]:
        assert len(body)==2*len(PHASES)
        for t,ch in zip(body[::2],body[1::2],strict=True):
            assert t["kind"]=="time" and t["phase"] not in times
            phase=t["phase"]
            assert t["prep"]==PHASES[phase] and t["inner"]==1 and t["wall_s"]>0
            assert set(t["samples"])==set(arms) and len(t["order"])==31
            assert all(sorted(row)==sorted(arms) for row in t["order"])
            assert all(len(s)==31 and min(s)>0 and all(isfinite(x) for x in s) for s in t["samples"].values())
            check(ch,"after_"+phase,True)
            times[phase]=t
    else:
        assert not body
    assert quality["valid"]==end["valid"]
    return dict(**quality,setup_s=setup["elapsed"],x_digest=setup["digest"],seconds=end["elapsed"],
                timed=int(bool(times)),prefix=setup["input_prefix"]),d,times


def load(folder,smoke=False,root=RESULTS):
    assert sum(1 for _ in verify())==672
    parent=[x for x in validate_manifest(root) if int(x["pr"]) in PRS]
    edits=manifest(root)
    device=set()
    distinct=set()
    for r in ((3,) if smoke else range(3)):
        inputs={}
        for p in PRS:
            raw=data(folder/f"{p}-{r}.jsonl.gz")
            env,e=raw[:2]
            assert env["seed"]==seed(p,r)
            assert e["kind"]=="change" and e["run"]==r and e["smoke"]==smoke and e["pr"]==p
            assert e["cudnn"]>0 and e["sm_count"]>0 and e["threads"]>0
            assert e["builds"]==edits and e["baseline"]==parent
            device.add((e["cudnn"],e["sm_count"],e["threads"]))
            schedule=order(p,r)
            samples=by(raw[2:-2],("pr","index"))
            bad=[]
            for j,(c,bag) in enumerate(zip(schedule,samples.values(),strict=True)):
                i=c["index"]
                assert all(t["pr"]==p and t["index"]==i and t["pos"]==j and t["run"]==r for t in bag)
                assert bag[0]["input_seed"]==value_seed(c,r)
                status,nodes,timing=checked(c,bag,e,smoke)
                if not status["valid"]:
                    bad.append(i)
                if p==78409 or c["volume"]:
                    key=(p,c["m"],c["t"],c["size"])
                    assert inputs.setdefault(key,status["x_digest"])==status["x_digest"]
                assert (p,i,status["x_digest"]) not in distinct
                distinct.add((p,i,status["x_digest"]))
                yield c,r,e["sm_count"],status,nodes,timing
            assert raw[-2]["kind"]=="complete" and raw[-2]["count"]==len(schedule)
            assert raw[-2]["failures"]==bad
    assert len(device)==1


def records(c,r,sms,nodes,times):
    for phase,t in times.items():
        samples=t["samples"]
        aa=pair(samples["old"],samples["aa"])
        for a in ARMS[c["pr"]][2:]:
            row=dict(pr=c["pr"],index=c["index"],phase=phase,arm=a,run=r,sms=sms,**nodes[a],
                     wall_s=t["wall_s"],aa=aa["ratio"],aadelta=aa["delta"],
                     stable=int(1/1.05<=aa["ratio"]<=1.05 or abs(aa["delta"])<2))
            for key,prefix in (("old",""),("aa","other_"),("twin","control_")):
                row.update({prefix+k:v for k,v in compare(samples[key],samples[a],FAMILY).items()
                            if k not in ("old_us","new_us") or key=="old"})
            yield row


def merged(c,group):
    row=collapse(c,group)
    for k in ("route","kernels","nodes","descriptor"):
        row[k],={t[k] for t in group}
    return row


def effects(cells):
    for (p,_,phase),items in sorted(by(cells,("pr","index","phase")).items()):
        m={t["arm"]:t for t in items}
        assert set(m)==set(ARMS[p][2:])
        a,b=m["new"],m["twin"]
        assert a["descriptor"]==b["descriptor"]
        other=({38602:"x4",78321:"bypass",78409:"single" if a["multiblock"] else "multi"})[p]
        for name in (*ARMS[p][3:],"focal"):
            x=m[other if name=="focal" else name]
            row=dict(**x,policy=name,natural=a["route"],original=a["ratio"],original_us=a["new_us"],
                     original_grid=a["grid"],original_block=a["block"],original_nodes=a["nodes"],
                     same=int(x["descriptor"]==a["descriptor"]),twin_ratio=b["ratio"],
                     agree=int(a["harm"]==b["harm"] and a["gain"]==b["gain"]))
            for s in ("","strict_"):
                loss=int(a[s+"harm"] and b[s+"harm"])
                win=int(a[s+"gain"] and b[s+"gain"])
                row.update({s+k:v for k,v in dict(at_risk=loss,benefit=win,
                    rescue=int(loss and x[s+"improved"] and x[s+"below"]),
                    reversal=int(loss and x[s+"gain"]),persist=int(loss and x[s+"harm"]),
                    retained=int(win and x[s+"gain"]),sacrificed=int(win and not x[s+"gain"]),
                    new_losses=int(not b[s+"harm"] and x[s+"harm"]),
                    traded=int(win and x[s+"harm"]),original_harm=a[s+"harm"],
                    original_gain=a[s+"gain"],original_floor=a[s+"harm2"]).items()})
            yield row


def totals(items):
    for (p,phase,policy),seq in sorted(by(items,("pr","phase","policy")).items()):
        keys=("panel","t","natural","public")
        if p==38602:
            keys+=("volume","inner","n","m")
        if p==78321:
            keys+=("width_rule","offset","center","m")
        if p==78409:
            keys+=("k","multiblock","offset","m")
        groups=[("all",seq),("added",[q for q in seq if q["source"]<0]),("prior",[q for q in seq if q["source"]>=0])]
        for key in keys:
            groups.extend((f"{key}={v}",bag) for (v,),bag in sorted(by(seq,(key,)).items()))
        for subset,data_ in groups:
            if not data_:
                continue
            flags=("original_harm","original_gain","original_floor","at_risk","benefit","rescue","persist",
                   "reversal","sacrificed","retained","new_losses","traded","harm","gain","improved","worse")
            yield dict(pr=p,phase=phase,policy=policy,subset=subset,n=len(data_),
                       **{k:sum(q[k] for q in data_) for k in ("agree","stable","same",*flags,*("strict_"+k for k in flags))},
                       median_original=median(q["original"] for q in data_),
                       median_ratio=median(q["ratio"] for q in data_),
                       median_factor=median(q["control"] for q in data_))


def contrast(cells):
    # Same k across neighboring inputs on opposite sides of a branch.
    panel=[x for x in cells if x["pr"]==78409 and x["panel"] in ("threshold","rows")]
    for tag in ("threshold","rows"):
        fields=("phase","k","center","m" if tag=="threshold" else "n")
        for _,bag in sorted(by([t for t in panel if t["panel"]==tag],fields).items()):
            m={(t["offset"],t["arm"]):t for t in bag}
            left,right=((-1,0) if tag=="threshold" else (0,1))
            if any((j,"new") not in m for j in (left,right)):
                continue
            a,b=m[left,"new"],m[right,"new"]
            assert a["route"]=="single" and b["route"]=="multi"
            yield dict(pr=78409,axis=tag,phase=a["phase"],k=a["k"],center=a["center"],
                       left=a["index"],right=b["index"],m1=a["m"],m2=b["m"],n1=a["n"],n2=b["n"],
                       ratio1=a["ratio"],ratio2=b["ratio"],harm1=a["harm"],harm2=b["harm"],
                       old=b["old_us"]/a["old_us"],new=b["new_us"]/a["new_us"],
                       single=m[right,"single"]["new_us"]/m[left,"single"]["new_us"],
                       multi=m[right,"multi"]["new_us"]/m[left,"multi"]["new_us"],
                       **{f"{v}{i}":m[j,v]["ratio"] for i,j in enumerate((left,right),1) for v in ("single","multi")})


def main(root=RESULTS,dest=ROOT):
    checks=[]
    runs=[]
    info={}
    traces=[]
    for c,r,sms,status,nodes,timing in load(root/"fw_dispatch",root=root):
        p,i=c["pr"],c["index"]
        assert info.setdefault((p,i),c)==c
        checks.append(dict(**c,run=r,**status))
        traces.extend(dict(pr=p,index=i,run=r,arm=a,**x) for a,x in nodes.items())
        if status["valid"]:
            runs.extend(records(c,r,sms,nodes,timing))
    cells=[]
    for (p,i,phase,a),group in sorted(by(runs,("pr","index","phase","arm")).items()):
        if len(group)!=3:
            continue
        cells.append(merged(info[p,i],group))
    cycles=list(effects(cells))
    exports=dict(checks=checks,nodes=traces,runs=runs,inputs=cells,effects=cycles,totals=list(totals(cycles)),
                 adjacent=list(contrast(cells)))
    for suffix,t in exports.items():
        write_csv(dest/("fw_dispatch_"+suffix+".csv"),t)


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("--smoke",type=Path)
    a=p.parse_args()
    if a.smoke:
        print(Counter((c["pr"],t["valid"],n["new"]["route"]) for c,r,s,t,n,z in load(a.smoke,True)))
    else:
        main()
