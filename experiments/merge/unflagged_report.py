"""Offline outcome calculations for additional model comparisons."""
from collections import Counter
from fractions import Fraction
from statistics import median
from .build import RESULTS
from .graph_report import ROOT,by
from .light_decisions import enough
from .stats import lower_rank,write_csv
from .unflagged_plan import ALL,ARMS,BLOCKS,cohort,plan,scopes
from .unflagged_suite import checked

LABELS=("loss","gain","inside","open","unstable","invalid")
FAMILY=160*2*2*2*2
RANK=lower_rank(BLOCKS,FAMILY)
assert RANK==5


def ratio(x,y):
    q=sorted(Fraction(b,a) for a,b in zip(x,y,strict=True))
    delta=sorted(Fraction(b-a,1000000) for a,b in zip(x,y,strict=True))
    r=dict(before=median(x)/1e6,after=median(y)/1e6,ratio=q[15],delta=delta[15])
    for prefix,k in (("",11),("joint_",RANK)):
        r.update({prefix+a:v for a,v in
                  (("lo",q[k-1]),("hi",q[-k]),("dlo",delta[k-1]),("dhi",delta[-k]))})
    return r


def timing(t):
    samples={a:enough(t["samples"][a]) for a in ARMS}
    aa=ratio(samples["old"],samples["aa"])
    if t["phase"] in ("full","first"):
        stable=abs(aa["ratio"]-1)<Fraction(1,100)
    else:
        stable=(Fraction(20,21)<=aa["ratio"]<=Fraction(21,20) or abs(aa["delta"])<2)
    result=dict(phase=t["phase"],stable=int(stable),aa_ratio=aa["ratio"],aa_delta=aa["delta"],wall_s=t["wall_s"])
    for a in ("old","aa"):
        for k,v in ratio(samples[a],samples["new"]).items():
            result[("main_" if a=="old" else "copy_")+k]=v
    return result


def verdict(lo,hi,stable,margin):
    if not stable:
        return "unstable"
    band=Fraction(margin,100) if margin else None
    a,b,c=(1-band,1+band,1+band) if band else (Fraction(10,11),Fraction(11,10),Fraction(6,5))
    if lo>c:
        return "loss"
    if hi<a:
        return "gain"
    if lo>a and hi<b:
        return "inside"
    return "open"


def decision(c,phase,valid,tied,runs):
    model=phase in ("full","first")
    out=dict(**c,phase=phase,valid=int(valid),ties=tied)
    if not valid:
        return dict(**out,stable=0,label="invalid",joint_label="invalid")
    assert [v["run"] for v in runs]==[0,1,2] and all(v["phase"]==phase for v in runs)
    confirm=runs[1:]
    stable=all(v["stable"] for v in confirm)
    out.update(stable=int(stable),aa_pct=100*max(abs(q["aa_ratio"]-1) for q in confirm))
    for r in runs:
        out["estimate"+str(r["run"])]=r["main_ratio"]
    for k in ("before","after","ratio","delta"):
        out[k]=median(t["main_"+k] for t in confirm)
    out["pct"]=100*(out["ratio"]-1)
    for prefix in ("","joint_"):
        def select(func,name):
            return func(t[ref+prefix+name] for t in confirm for ref in ("main_","copy_"))
        lo,hi=select(min,"lo"),select(max,"hi")
        dlo,dhi=select(min,"dlo"),select(max,"dhi")
        label=verdict(lo,hi,stable,1 if model else None)
        out.update({prefix+"lo":lo,prefix+"hi":hi,prefix+"dlo":dlo,prefix+"dhi":dhi,prefix+"label":label})
        if model:
            for margin in (2,5):
                out[prefix+"band"+str(margin)]=verdict(lo,hi,stable,margin)
        else:
            out[prefix+"plus2"]=int(label=="loss" and dlo>2)
    return out


def tables(root=RESULTS,dest=ROOT):
    members=cohort(dest)
    records,checks,runs,alerts=[],[],[],[]
    for p,m in ALL:
        for r in (3,0,1,2):
            folder=root.parent/"attempts/unflagged_preflight" if r==3 else root/"unflagged"
            groups,failed=checked(folder,p,m,r,root)
            if r==3:
                assert not failed
            for rows in groups:
                initial,setup,finish=rows[0],rows[1],rows[-1]
                t=dict(**initial["c"],run=r)
                records.append(dict(**t,valid=int(finish["valid"]),tied=initial["tied"],seconds=finish["seconds"],
                                    first=initial["sites"][0]["input"],baseline=initial["baseline"],
                                    peak_mib=setup["allocated"]/2**20,background=setup["composition"]["background"],
                                    nodes=setup["composition"]["remaining"]))
                for q in rows:
                    if q["kind"]=="check":
                        for a,v in q["checks"].items():
                            for j,metric in enumerate(v["quality"]):
                                checks.append(dict(**t,phase=q["phase"],stage=q["stage"],arm=a,index_out=j,
                                                   inputs=q["inputs"],guards=v["guards"],written=v["written"],**metric))
                    if q["kind"]=="time":
                        runs.append(dict(**t,**timing(q)))
    observed=by(runs,("pr","model","index","phase"))
    for (p,m,j),batch in sorted(by(records,("pr","model","index")).items()):
        c=next(t for t in plan(p,m,0) if t["index"]==j)
        assert [t["run"] for t in batch]==[3,0,1,2]
        valid=all(t["valid"] for t in batch)
        for phase in scopes(m):
            calls=observed.get((p,m,j,phase),[])
            alerts.append(decision(c,phase,valid,sum(t["tied"] for t in batch[1:]),calls))
    assert len(records)==224 and len(alerts)==160
    cases=[]
    for (p,m,j),group in sorted(by(alerts,("pr","model","index")).items()):
        q={t["phase"]:t for t in group}
        assert set(q)==set(scopes(m))
        z=q["full"]
        out={k:z[k] for k in ("pr","model","op","context","index","length","batch","dtype","sites","valid","ties")}
        out.update(url=members[p],eligible=int(z["label"] not in ("unstable","invalid")))
        for phase,x in q.items():
            for k in ("pct","ratio","before","after","delta","lo","hi","label","joint_label","plus2","band2","band5"):
                if k in x:
                    out[phase+"_"+k]=x[k]
        out.update(opposite=int({q["local"]["label"],z["label"]}=={"gain","loss"}),
                   first_opposite=int("first" in q and {q["first"]["label"],z["label"]}=={"gain","loss"}))
        cases.append(out)
    assert len(cases)==56
    totals=[]
    for (p,),group in sorted(by(cases,("pr",)).items()):
        data=dict(pr=p,url=members[p],op=group[0]["op"],models=len({q["model"] for q in group}),
                  settings=len(group),eligible=sum(t["eligible"] for t in group))
        for tag in ("local_label","full_label","full_joint_label","full_band2","full_band5","first_label","site_label"):
            labels=Counter(t.get(tag,"invalid") for t in group if tag.split("_")[0] in scopes(t["model"]))
            assert labels.keys()<=set(LABELS)
            for label in LABELS:
                data[tag+"_"+label]=labels[label]
        data.update(any_loss=int(bool(data["full_label_loss"])),any_gain=int(bool(data["full_label_gain"])),
                    tied=sum(t["ties"]>0 for t in group),local_flip=sum(t["opposite"] for t in group),
                    first_flip=sum(t["first_opposite"] for t in group))
        totals.append(data)
    return dict(records=records,checks=checks,runs=runs,effects=alerts,settings=cases,changes=totals)


def unbox(rows):
    return [{k:float(v) if isinstance(v,Fraction) else v for k,v in t.items()} for t in rows]


def main(root=RESULTS,dest=ROOT):
    reports=tables(root,dest)
    for name,rows in reports.items():
        write_csv(dest/f"unflagged_{name}.csv",unbox(rows))
    print("Complete models",Counter(x["full_label"] for x in reports["settings"]))


if __name__=="__main__":
    main()
