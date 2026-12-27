"""Validate observed Tile launch decisions, test repair and recovery of prior cases."""
from argparse import ArgumentParser
from collections import Counter,defaultdict
from statistics import median
from math import prod
from pathlib import Path

import numpy as np

from .build import RESULTS
from .design import read
from .ggml_report import elapsed
from .graph_report import ROOT,by
from .ort_design import state
from .rollback_build import PR,MANIFEST,PREVIOUS,CHANGES,VARIANTS,FIX
from .rollback_design import ARMS,PHASES,verify,seed,schedule,grid
from .stats import write_csv,pair,bound,data

CONTRASTS=(("old","new"),("new","fix"),("old","fix"),("new","from_input"),
           ("new","from_output"),("from_input","from_output"),("from_input","fix"),("from_output","fix"))


def libraries(root):
    all_rows=read(root/MANIFEST)
    rows={r["arm"]:r for r in all_rows}
    prior={x["side"]:x for x in read(root/PREVIOUS) if int(x["pr"])==PR}
    assert len(all_rows)==len(rows)==6
    assert len({(x["arch"],x["flags"],x["wrapper"]) for x in all_rows if x["arm"]!="old"})==1
    assert len({(x["arch"],x["flags"]) for x in all_rows})==1
    for name in rows:
        assert rows[name]["sha"]==CHANGES.get(name,FIX)
    for side in ("old","new"):
        assert all(prior[side][k]==rows[side][k] for k in ("source","inputs","compiled"))
    assert all(rows["new"][k]==rows["pre_fix"][k] for k in ("source","inputs","compiled"))
    assert len({rows[x]["raw"] for x in VARIANTS})==1
    assert len({rows[x]["source"] for x in VARIANTS})==3
    return all_rows


def expected(p,arm):
    if arm in ("old","aa"):
        return "old",(p["size"]+255)//256
    if p["stratum"]=="general":
        return "general",(p["size"]+1023)//1024
    if arm=="from_output" or arm=="fix" and p["selected"]=="output":
        return "output",(p["size"]+1023)//1024
    return "input",p["blocks"]


def launches(p,arms):
    assert set(arms)==set(ARMS)
    assert arms["aa"]==arms["old"]
    for arm,sequence in arms.items():
        cmd,=sequence
        assert cmd["kind"]==cmd["status"]==0 and cmd["kernel"] and cmd["block"]==[256,1,1]
        kernel=cmd["kernel"]
        path,n=expected(p,arm)
        assert cmd["grid"]==[n,1,1],(p["index"],arm,path,n,cmd)
        assert ("Memcpy" in kernel)==(p["stratum"]!="general")
        if path in ("input","output"):
            if arm!="new":
                assert ("From"+path.capitalize()) in kernel
            if path=="input":
                pattern="aligned_vectorIfLi"+str(p["vector"])
                assert (pattern in kernel if p["vector"]!=1 else "aligned_vector" not in kernel)
        yield dict(arm=arm,path=path,n=n,**cmd)


def parse(run,root,path,cases,checks,nodes,smoke=False):
    lines=data(path)
    assert lines[0]["seed"]==seed(run)
    assert lines[1]["smoke"]==smoke and lines[1]["builds"]==libraries(root)
    assert lines[-2]["kind"]=="complete"
    groups=by(lines[2:-2],("index",))
    assert len(groups)==len(cases)
    fingerprints={}
    invalid=[]
    for pos,(((idx,),group),p) in enumerate(zip(groups.items(),schedule(run),strict=True)):
        assert cases[idx]==p and group[0]["params"]==state(p)
        assert group[0]["input_seed"]==seed(run)+p["source_id"]
        assert all((x["position"],x["run"])==(pos,run) for x in group)
        stages=[]
        valid=True
        base=dict(index=idx,run=run)
        for z in group:
            if z["kind"]!="check":
                continue
            stages.append(z["stage"])
            assert set(z["wrong"])==set(ARMS)
            assert z["valid"]==(z["margin"] and z["intact"] and not any(z["wrong"].values()))
            valid=valid and z["valid"]
            checks.append(dict(**base,stage=z["stage"],margin=int(z["margin"]),intact=int(z["intact"]),
                               valid=int(z["valid"]),**z["wrong"]))
        if not valid:
            invalid.append(idx)
        setup=[v for v in group if v["kind"]=="setup"]
        phases={v["phase"]:v for v in group if v["kind"]=="time"}
        kind=group[-1]["kind"]
        if setup:
            meta,=setup
            assert set(phases)==(set() if smoke else set(PHASES))
            assert stages==["initial","captured",*phases] and kind=="finish" and group[-1]["valid"]==valid
            nodes.extend(dict(**base,**x) for x in launches(p,meta["commands"]))
            h=meta["output_digest"]
            if p["src"] in ("scale","align"):
                assert len(h)==64 and h==fingerprints.setdefault(p["pair"],h)
            else:
                assert h==""
        else:
            assert kind=="invalid" and not phases and not valid
            h=""
        if smoke:
            assert valid
            continue
        for phase in PHASES:
            for left,right in CONTRASTS:
                r=dict(**base,phase=phase,left=left,right=right,valid=int(valid),output_digest=h)
                if phases:
                    samples=elapsed(phases[phase],ARMS)
                    a,b=samples[left],samples[right]
                    dup=pair(samples["old"],samples["aa"])
                    r.update(**pair(a,b),strict_lo=bound(np.divide(b,a),len(cases)*2*2),
                             aa=dup["ratio"],aa_us=dup["delta"],
                             stable=int(1/1.05<=dup["ratio"]<=1.05 or abs(dup["delta"])<2),
                             wall=phases[phase]["wall_s"],seconds=group[-1]["elapsed"])
                yield r
    assert lines[-2]["failures"]==invalid
    if not invalid:
        assert len(fingerprints)==17


def summarize(trials,records):
    for (idx,phase,left,right),group in sorted(by(trials,("index","phase","left","right")).items()):
        a,b,c=sorted(group,key=lambda x:x["run"])
        assert (a["run"],b["run"],c["run"])==(0,1,2)
        row=dict(index=idx,phase=phase,left=left,right=right,valid=int(all(x["valid"] for x in group)),
                 timed=sum("ratio" in z for z in group))
        for r in group:
            row["ratio"+str(r["run"])]=r.get("ratio")
        if row["valid"]:
            stable=min(b["stable"],c["stable"])
            lo,hi=min(b["lo"],c["lo"]),max(b["hi"],c["hi"])
            delta_lo=min(b["delta_lo"],c["delta_lo"])
            l=min(b["strict_lo"],c["strict_lo"])
            row.update(stable=stable,lower=lo,upper=hi,harm=int(lo>1.2),gain=int(hi<1/1.1),
                       strict_lo=l,delta_lower=delta_lo,robust=int(stable and l>1.2 and lo>1.2 and delta_lo>2),
                       faster=int(hi<1.),slower=int(lo>1.),aa=max(abs(x["aa"]-1) for x in (b,c)),
                       **{k:median(r[k] for r in (a,b,c)) for k in ("ratio","old_us","new_us","delta")})
        yield row


def bridge(results,cases):
    for (idx,phase),group in sorted(by(results,("index","phase")).items()):
        r={(z["left"],z["right"]):z for z in group}
        assert set(r)==set(CONTRASTS)
        valid=all(z["valid"] for z in group)
        p=cases[idx]
        row=dict(**state(p),phase=phase,valid=int(valid))
        if valid:
            submitted=r["old","new"]
            repair=r["new","fix"]
            total=r["old","fix"]
            alt="from_input" if p["selected"]=="output" else "from_output"
            choice=r[alt,"fix"]
            row.update(confirmed=submitted["harm"],robust=submitted["robust"],
                       repaired=int(submitted["harm"] and repair["faster"] and total["upper"]<=1.2),
                       residual=total["harm"],introduced=repair["harm"],stable=submitted["stable"],
                       alternative=alt,choice_loss=choice["harm"],choice_robust=choice["robust"],
                       choice_ratio=choice["ratio"],choice_gain=choice["gain"],
                       old_us=submitted["old_us"],new_us=submitted["new_us"],fix_us=total["new_us"],
                       input_us=r["new","from_input"]["new_us"],output_us=r["new","from_output"]["new_us"],
                       after=total["ratio"],before=submitted["ratio"],fix=repair["ratio"],
                       out_in=r["from_input","from_output"]["ratio"],
                       in_new=r["new","from_input"]["ratio"],out_new=r["new","from_output"]["ratio"])
        yield row


def report(root=RESULTS,dest=ROOT):
    verify()
    cases=grid()
    checks,nodes=[],[]
    trials=[r for run in range(3) for r in parse(run,root,root/"rollback"/f"tile-{run}.jsonl.gz",
                                                cases,checks,nodes)]
    rows=list(summarize(trials,cases))
    joined=list(bridge(rows,cases))
    assert len(joined)==len(cases)*len(PHASES)
    for name,items in dict(checks=checks,layouts=nodes,runs=trials,summary=rows,cases=joined).items():
        write_csv(dest/f"rollback_{name}.csv",items)
    print("Tile samples",len(joined),"invalid",sum(1-x["valid"] for x in joined))


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("--smoke",type=Path)
    args=p.parse_args()
    if args.smoke:
        verify()
        assert not list(parse(0,RESULTS,args.smoke,grid(),[],[],True))
        print("Preflight passed")
    else:
        report()
