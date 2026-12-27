"""Read all PRs, retain invalid attempts, and identify reversals anchored to a published row."""
from collections import Counter
from fractions import Fraction
from hashlib import sha256
from math import isfinite, log, exp
from statistics import median

from .build import RESULTS
from .graph_report import ROOT, by
from .neighbors_design import (FRAME, ORIGINS, read, encode, construct,
                                schedule, input_seed, verify)
from .neighbors_suite import check
from .stats import data, lower_rank, median_indices, write_csv

VERSIONS=("old","aa")
PREP=("graph","direct")
N=2455
RANK=lower_rank(31,N*2*2*2*2*2)
assert RANK==3
indices=sorted(median_indices(31))
assert [indices[j] for j in (249,250,9749,9750)]==[10,10,20,20]
MANIFEST={"I":"ggml_build","J":"ort_builds","K":"aten_builds","L":"lanes_builds","FW":"framework_builds"}


def ticks(seq):
    """Work on the decimal timer grid so exact threshold ties receive one decision."""
    assert len(seq)==31 and all(isfinite(v) and v>0 for v in seq)
    values=[round(v*1_000_000) for v in seq]
    assert all(t/1_000_000==v for t,v in zip(values,seq,strict=True))
    return values


def pair(x,y):
    rate=sorted(Fraction(b,a) for a,b in zip(x,y,strict=True))
    delta=sorted((b-a)/1_000_000 for a,b in zip(x,y,strict=True))
    assert len(rate)==len(delta)==31
    r=rate[15]
    return dict(before=median(x)/1e6,after=median(y)/1e6,ratio=float(r),lo=float(rate[10]),
                hi=float(rate[20]),low=float(rate[RANK-1]),high=float(rate[-RANK]),
                delta=delta[15],dlo=delta[10],dhi=delta[20],dlow=delta[RANK-1],dhigh=delta[-RANK],
                num=r.numerator,den=r.denominator)


def launches(nodes,level):
    # A captured-node multiset, without program addresses or any guarantee of internal branches.
    def token(x):
        if x["kind"]!=0:
            return str(x["kind"])
        assert x.get("kernel") and not x["status"]
        keys=("kernel","block","shared","grid")[:level]
        return encode([x[k] for k in keys])
    return sha256(encode(sorted(token(x) for x in nodes)).encode()).hexdigest()


def checked_file(root,p,trial):
    path=root/"neighbors"
    failed=check(path,p,trial)
    content=data(path/f"{p}-{trial}.jsonl.gz")
    f=FRAME[p]
    hdr=content[1]
    meta=hdr["builds"]
    compiled=[t for t in read(root/(MANIFEST[f]+".csv")) if int(t["pr"])==p]
    if f=="I":
        meta=[{k:str(v) for k,v in meta[t["side"]].items()} for t in compiled]
    assert len(compiled)==2 and compiled==meta
    assert hdr["phase"]==("direct" if f=="I" else "graph")
    assert not content[0]["hw"]["other"] and not content[-1]["hw"]["other"]
    body=content[2:-2]
    parts=by(body,("pos","index"))
    inputs=schedule(p,trial)
    assert len(parts)==len(inputs)
    for pos,t in enumerate(inputs):
        i=t["index"]
        rows=parts[pos,i]
        assert all((x["run"],x["pr"])==(trial,p) for x in rows)
        assert rows[0]["kind"]=="open_input" and rows[-1]["kind"]=="close_input"
        valid=i not in failed
        status=[x for x in rows if x["kind"] in ("reference","check","finish")]
        reason=[x["reason"] for x in rows if x["kind"]=="invalid"]
        assert valid==(not reason and bool(status) and all(x["valid"] for x in status))
        if f in ("K","L"):
            case,=[x for x in rows if x["kind"]=="case"]
            assert case["params"]==t and case["draw"]==input_seed(p,trial)
        checks=[x for x in rows if x["kind"]=="check"]
        times=[x for x in rows if x["kind"]=="time"]
        arm={"old","aa","new"}
        if t.get("control"):
            arm.add(t["control"])
        for check_row in checks:
            if check_row["valid"]:
                assert check_row["intact"] and check_row.get("guards",True)
                if f=="FW":
                    assert all(x["valid"] for x in check_row["quality"].values())
                if f=="L":
                    assert all(check_row["exact"].values())
        for x in times:
            assert x["inner"]==1 and x["prep"]=="evict" and not x["hw"]["other"]
            assert sorted(x["samples"])==sorted(arm)
            assert len(x["order"])==31 and all(sorted(z)==sorted(arm) for z in x["order"])
            assert x["wall_s"]>0
        profile={}
        if valid:
            assert set(x["phase"] for x in times)==set(PREP) and len(times)==2
            assert Counter(x["stage"] for x in checks)==Counter(["initial","capture" if f in ("K","L") else "captured",*PREP])
            assert rows[-2]["kind"]=="finish"
            setup,=[x for x in rows if x["kind"]=="setup"]
            nodes=setup["nodes"]
            assert set(nodes)==arm
            assert launches(nodes["old"],4)==launches(nodes["aa"],4)
            for side in ("old","new"):
                for label,k in (("names",1),("block",3),("grid",4)):
                    profile[side+"_"+label]=launches(nodes[side],k)
        name=",".join(reason) if reason else "failed_check" if not valid else ""
        for phase in PREP:
            base=dict(frame=f,pr=p,index=i,run=trial,pos=pos,phase=phase,
                      primary=int(hdr["phase"]==phase),valid=int(valid),reason=name,
                      cost=rows[-1]["cost"],checks=len(checks),**profile)
            if valid:
                time,=[x for x in times if x["phase"]==phase]
                observations={k:ticks(s) for k,s in time["samples"].items()}
                dup=pair(observations["old"],observations["aa"])
                control=int(20/21<=dup["ratio"]<=1.05 or abs(dup["delta"])<2)
                base.update(aa_ok=control,control_ratio=dup["ratio"],control_delta=dup["delta"],wall=time["wall_s"])
                for ref in VERSIONS:
                    stats=pair(observations[ref],observations["new"])
                    base.update({ref+"_"+k:v for k,v in stats.items()})
            yield base


def source_gains(dest):
    inputs=read(ORIGINS)
    earlier=read(dest/"review_matched.csv")
    frameworks=read(dest/"fw_published_rows.csv")
    for x in inputs:
        fw=x["frame"]=="FW"
        table=frameworks if fw else earlier
        row,=[q for q in table if (q["pr"],q["index"])==(x["pr"],x["index"])]
        yield (int(x["pr"]),int(x["index"])),float(row["public_speed" if fw else "published"])


def effects(g,measure,public):
    ordered=sorted(measure,key=lambda t:t["run"])
    assert [t["run"] for t in ordered]==[0,1,2]
    initial,first,last=ordered
    valid=all(t["valid"] for t in ordered)
    stable=valid and first["aa_ok"] and last["aa_ok"]
    source=g["overlap"]=="public"
    published=public[g["pr"],g["prior_index"]] if source else ""
    t=dict(**{k:v for k,v in g.items() if k!="params"},phase=initial["phase"],
           primary=initial["primary"],printed=published,printed_fast=int(source and published>=1.10),
           valid=int(valid),stable=int(stable),screen_ok=initial["valid"],cost=initial["cost"],
           alarm=int(initial["valid"] and initial["old_ratio"]>1.20),
           status="invalid" if not valid else "unstable" if not stable else "open",
           loss=0,gain=0,plus2=0,joint_loss=0,joint_gain=0,joint_plus2=0)
    for obs in ordered:
        r=obs["run"]
        if obs["valid"]:
            t.update({f"ratio{r}":obs["old_ratio"],f"aa{r}":obs["control_ratio"],f"delta{r}":obs["old_delta"]})
    if valid:
        for key in ("before","after","ratio","delta"):
            t[key]=median(obs["old_"+key] for obs in ordered)
        for label in ("names","block","grid"):
            for side in ("old","new"):
                k=side+"_"+label
                t[k]=first[k] if first[k]==last[k]==initial[k] else ""
        for label,fn in (("lo",min),("hi",max),("low",min),("high",max),
                         ("dlo",min),("dhi",max),("dlow",min),("dhigh",max)):
            t[label]=fn(u[ref+"_"+label] for u in (first,last) for ref in VERSIONS)
        if stable:
            for prefix,lo,hi in (("","lo","hi"),("joint_","low","high")):
                t[prefix+"loss"]=int(t[lo]>1.20)
                t[prefix+"gain"]=int(t[hi]<10/11)
                t[prefix+"plus2"]=int(t[prefix+"loss"] and t["d"+lo]>2)
            t["status"]=("loss" if t["loss"] else "gain" if t["gain"] else
                         "inside" if t["lo"]>10/11 and t["hi"]<1.10 else "open")
            assert t["joint_loss"]<=t["loss"] and t["joint_gain"]<=t["gain"]
    t["located"]=t["alarm"]*t["loss"]
    return t


def panel_score(v):
    """A ratio exactly equal to the per-row cap is allowed."""
    if not all(t["valid"] for t in v):
        return {}
    result={}
    for ref in VERSIONS:
        ratios=[Fraction(t[ref+"_num"],t[ref+"_den"]) for t in v]
        product=Fraction(1)
        for x in ratios:
            product*=x
        score=exp(-sum(map(log,ratios))/len(ratios))
        result[ref+"_speed"]=score
        result[ref+"_worst"]=float(max(ratios))
        result[ref+"_pass"]=int(product<=Fraction(10,11)**len(v) and max(ratios)<=Fraction(6,5))
    return result


def differences(a,b):
    for name in ("names","block","grid"):
        for side in ("old","new"):
            field=side+"_"+name
            u=a.get(field)
            v=b.get(field)
            yield field+"_changed","" if not u or not v else int(u!=v)


def linked(rows,edits):
    """One pair per origin and destination, preserving all ways of generating the edit."""
    byindex={x["index"]:x for x in rows}
    assert len(byindex)==len(rows)
    inputs=by([e for e in edits if e["status"]=="test"],("index","target"))
    for (src,dst),steps in sorted(inputs.items()):
        a,b=byindex[src],byindex[dst]
        assert a["overlap"]=="public" and b["overlap"]!="public"
        assert all(len({x[k] for x in steps})==1 for k in ("original","axis","base","value"))
        e=steps[0]
        actions=[x["action"] for x in steps]
        unit=abs(e["base"]-e["value"])==1
        assert unit==bool({"minus","plus"}.intersection(actions))
        kind="arity" if e["axis"]=="k" or e["axis"].startswith("r") else "shape"
        exp=a["printed_fast"]*a["gain"]
        result=dict(pr=a["pr"],frame=a["frame"],phase=a["phase"],primary=a["primary"],
                    origin=src,source=e["original"],target=dst,overlap=b["overlap"],kind=kind,axis=e["axis"],
                    before=e["base"],after=e["value"],actions=" ".join(actions),unit=int(unit),
                    half=int("half" in actions),small=int("small" in actions),
                    boundary=int(any(x.startswith("power") for x in actions)),
                    distance=max(e["value"]/e["base"],e["base"]/e["value"]),
                    published=a["printed"],eligible=exp,local_gain=a["gain"],
                    comparable=a["stable"]*b["stable"],loss=b["loss"],
                    reversal=exp*b["loss"],reversal2=exp*b["plus2"],
                    local_reversal=a["gain"]*b["loss"],
                    joint_reversal=a["printed_fast"]*a["joint_gain"]*b["joint_loss"],
                    joint_reversal2=a["printed_fast"]*a["joint_gain"]*b["joint_plus2"],
                    located=exp*b["located"],**dict(differences(a,b)))
        for row,prefix in ((a,"base_"),(b,"edit_")):
            for k in ("status","before","after","ratio","lo","hi","low","high","delta",
                      "dlo","dhi","ratio0","ratio1","ratio2","stratum","size"):
                result[prefix+k]=row.get(k,"")
        yield result


def panels(inputs,edges,measure):
    p=inputs[0]["pr"]
    head=[x for x in inputs if x["overlap"]=="public"]
    extra=[x for x in inputs if x["overlap"]!="public"]
    plan=by([t for t in measure if t["index"]<len(head)],("run",))
    assert len(head)+len(extra)==len(inputs)
    assert all(len(plan[j,])==len(head) for j in range(3))
    scores=[panel_score(plan[j,]) for j in range(3)]
    gate_all=all(t["stable"] for t in head)
    replay=bool(gate_all and scores[0]["old_pass"])
    repeat=bool(gate_all and all(s[k+"_pass"] for s in scores for k in VERSIONS))
    assert not repeat or replay
    rec=dict(pr=p,frame=inputs[0]["frame"],sample="framework" if FRAME[p]=="FW" else "later",
             phase=inputs[0]["phase"],primary=inputs[0]["primary"],public=len(head),additional=len(extra),
             stable_public=sum(r["stable"] for r in head),stable_extra=sum(r["stable"] for r in extra),
             complete=int(all(t["valid"] for t in inputs)),stable=int(all(t["stable"] for t in inputs)),
             replay=int(replay),repeat=int(repeat),fast=sum(x["printed_fast"]*x["gain"] for x in head),
             extra_cost_s=sum(x["cost"] for x in extra),public_cost_s=sum(x["cost"] for x in head))
    for trial,score in enumerate(scores):
        for k,v in score.items():
            rec[k+str(trial)]=v
    for k in ("loss","gain","alarm","located","joint_loss","plus2","joint_plus2"):
        rec[k]=sum(t[k] for t in extra)
    for tag,g in (("all",edges),("unit",[e for e in edges if e["unit"]])):
        for k in ("loss","reversal","joint_reversal","reversal2","joint_reversal2","local_reversal"):
            chosen=[e for e in g if e[k]]
            rec[tag+"_"+k]=len({e["target"] for e in chosen})
        signals=[e for e in g if e["reversal"]]
        rec[tag+"_origins"]=len({e["origin"] for e in signals})
        if signals:
            critical=max(signals,key=lambda e:(e["edit_lo"],-e["source"],-e["target"]))
            for k in ("source","target","before","after","axis","base_ratio","edit_ratio","edit_delta"):
                rec[tag+"_worst_"+k]=critical[k]
    assert rec["loss"]==rec["all_loss"]
    return rec


def membership(k,x):
    if k=="all":
        return True
    if k=="unit_shape":
        return x["unit"] and x["kind"]=="shape"
    if k=="unit_arity":
        return x["unit"] and x["kind"]=="arity"
    if k=="unit_outside":
        return x["unit"] and x["overlap"]=="new"
    return x[k]


def summarize(cases,edges,progress):
    """Report per-PR totals on each nested set and by eligibility."""
    cells={(x["pr"],x["phase"],x["index"]):x for x in cases}
    for mode in ("primary","direct","graph"):
        for sample in ("later","framework"):
            chosen=[x for x in progress if (x["primary"] if mode=="primary" else x["phase"]==mode)
                    and x["sample"]==sample]
            assert len(chosen)==(9 if sample=="later" else 8)
            for label in ("fixed","replay","repeat"):
                prs=[x for x in chosen if label=="fixed" or x[label]]
                pairs={(x["pr"],x["phase"]) for x in prs}
                panels=[x for x in edges if (x["pr"],x["phase"]) in pairs]
                for k in ("all","unit","unit_shape","unit_arity","unit_outside","half","small","boundary"):
                    data=[x for x in panels if membership(k,x)]
                    origins={(t["pr"],t["phase"],t["origin"]) for t in data}
                    targets={(t["pr"],t["phase"],t["target"]) for t in data}
                    row=dict(sample=sample,mode=mode,gate=label,edits=k,changes=len(prs),
                             origins=len(origins),eligible=sum(cells[u]["printed_fast"]*cells[u]["gain"] for u in origins),
                             eligible_prs=len({e["pr"] for e in data if e["eligible"]}),
                             links=len(data),comparable=sum(t["comparable"] for t in data),
                             destinations=len(targets),valid=sum(cells[u]["valid"] for u in targets),
                             stable=sum(cells[u]["stable"] for u in targets))
                    for test in ("loss","reversal","joint_reversal","reversal2","joint_reversal2","local_reversal"):
                        x=[v for v in data if v[test]]
                        row.update({test+"_links":len(x),test+"_origins":len({(v["pr"],v["origin"]) for v in x}),
                                    test+"_destinations":len({(v["pr"],v["target"]) for v in x}),
                                    test+"_prs":len({v["pr"] for v in x})})
                    yield row


def main(root=RESULTS,dest=ROOT):
    verify()
    public=dict(source_gains(dest))
    assert len(public)==171
    runs,inputs,edges,progress=[],[],[],[]
    for p in FRAME:
        _,proposals,grid=construct(p)
        measurements=[t for j in range(3) for t in checked_file(root,p,j)]
        assert len(measurements)==2*len(grid)*3
        runs.extend(measurements)
        for phase in PREP:
            batch=[x for x in measurements if x["phase"]==phase]
            groups=by(batch,("index",))
            cases=[effects(g,groups[g["index"],],public) for g in grid]
            inputs.extend(cases)
            edits=list(linked(cases,proposals))
            edges.extend(edits)
            progress.append(panels(cases,edits,batch))
    assert len(inputs)==2*N and len(progress)==34 and sum(x["unit"] for x in edges)==2*975
    summary=list(summarize(inputs,edges,progress))
    for name,values in (("runs",runs),("inputs",inputs),("links",edges),
                        ("panels",progress),("summary",summary)):
        write_csv(dest/f"neighbors_{name}.csv",values)
        print(name,len(values))
    for x in summary:
        if x["mode"]=="primary" and x["edits"]=="unit":
            print(x["gate"],x["sample"],x["changes"],x["reversal_prs"],x["joint_reversal_prs"])


if __name__=="__main__":
    main()
