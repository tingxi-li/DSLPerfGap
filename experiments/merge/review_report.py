"""Numerical reports, reconstructed panels and held workloads at PR level."""
from itertools import groupby
from math import isclose
from statistics import geometric_mean as gm

from .design import read
from .frontier import PRIMARY
from .ggml_report import gate
from .graph_report import ROOT
from .review_sources import (ALTERNATE,APPROX,FILES,PAIRS,TABLE,verify_claims,verify_pairs)
from .stats import write_csv


def group(items,key):
    return {k:list(g) for k,g in groupby(sorted(items,key=key),key=key)}


def evidence():
    claims,pairs=read(TABLE),read(PAIRS)
    verify_claims(claims)
    verify_pairs(pairs,claims)
    return claims,pairs


def reported(pairs):
    """One decision per device. Collapse replicate reports before sizes."""
    reports=[]
    for (p,d),rows in group(pairs,lambda r:(int(r["pr"]),r["device"])).items():
        cells=group(rows,lambda t:int(t["index"]))
        values=[gm(float(q["speedup"]) for q in col) for col in cells.values()]
        exact=p not in APPROX
        decision=gate([1/v for v in values]) if exact else {}
        reports.append(dict(frame=rows[0]["frame"],pr=p,device=d,metric=rows[0]["metric"],
                            comparator=rows[0]["basis"],entries=len(rows),unique=len(cells),
                            exact=int(exact),**decision))
    summaries={}
    for p,rows in group(reports,lambda r:r["pr"]).items():
        base=dict(reports=len(rows),entries=sum(q["entries"] for q in rows),exact=rows[0]["exact"],
                  alternatives=int(p in ALTERNATE),comparator=rows[0]["comparator"],metric=rows[0]["metric"])
        if base["exact"]:
            base.update(reported_min=min(q["speed"] for q in rows),reported_max=max(q["speed"] for q in rows),
                        reported_worst=max(q["worst"] for q in rows),reported_pass=min(q["passed"] for q in rows),
                        reported_all=min(q["strict"] for q in rows))
        summaries[p]=base
    return reports,summaries


def load(dest,frame):
    name=FILES[frame]
    def table(word):
        for v in read(dest/(name+"_"+word+".csv")):
            if (v.get("phase",PRIMARY[frame])==PRIMARY[frame] and v.get("queries","all")=="all"
                    and v.get("relation","primary")=="primary"):
                yield v
    gates={}
    for g in table("gates"):
        k=int(g["pr"]),g["gate"]
        assert k not in gates
        gates[k]=g
    return (gates,group(table("cells"),lambda r:int(r["pr"])),
            group(table("runs"),lambda r:(int(r["pr"]),int(r["index"]))))


def check(g,example,test,runs,f,p):
    assert len(test)==int(g["n_held"])==16 and example
    assert int(next(g[k] for k in ("examples","selected","n_selected") if k in g))==len(example)
    assert len({int(v["index"]) for v in example+test})==16+len(example)
    complete=all(int(v["valid"]) for v in example+test)
    eligible=complete and p!=18362
    assert int(g["complete"])==complete and int(g.get("eligible",g["complete"]))==eligible
    result=dict(complete=int(complete),eligible=int(eligible),admitted=0,repeated=0)
    if all(int(q["valid"]) for q in example):
        for run in range(3):
            reconstructed=gate([float(v[f"ratio{run}"]) for v in example])
            for k,val in reconstructed.items():
                assert isclose(float(g[k+str(run)]),val,rel_tol=1e-10)
                result[k+str(run)]=val
        result.update(admitted=int(eligible and result["passed0"]),
                      repeated=int(eligible and all(result[f"passed{r}"] for r in range(3))))
    else:
        assert not g["speed0"] and not g["passed0"]
    assert result["admitted"]==int(g["primary"])
    assert result["repeated"]==int(g.get("repeated",g.get("stable")) or 0)
    if eligible:
        harms=0
        plus=0
        for v in test:
            a,b,c=sorted(runs[p,int(v["index"])],key=lambda q:int(q["run"]))
            assert [int(t["run"]) for t in (a,b,c)]==[0,1,2] and all(int(t["valid"]) for t in (a,b,c))
            loss=min(float(u["lo"]) for u in (b,c))>1.20
            assert loss==int(v["harmed"])
            harms+=loss
            plus+=int(loss and min(float(u["delta_lo"]) for u in (b,c))>2)
        assert int(g["harm"])==(harms>0)
        assert int(g["harmful_inputs" if f in "IJ" else "harms"])==harms
        result.update(held_harmed=harms,held_plus2=plus,held_ratio=float(g["worst"]),
                      confirmed=int(result["admitted"] and harms>0),
                      confirm_repeat=int(result["repeated"] and harms>0),
                      confirm_plus2=int(result["admitted"] and plus>0))
    return result


def reconstruct(dest=ROOT,include="IJKLM"):
    claims,pairs=evidence()
    reports,summary=reported(pairs)
    expected=group(pairs,lambda r:int(r["pr"]))
    subjects=[]
    panels=[]
    matched=[]
    for f in include:
        gates,cells,runs=load(dest,f)
        for x in claims:
            if x["frame"]!=f:
                continue
            p=int(x["pr"])
            work=cells[p]
            test=[t for t in work if t["dev"]=="0" and t["core"]=="1"]
            dev=[t for t in work if t["dev"]=="1"]
            assert len(dev)==1
            baseline=gates[p,"anchor" if f=="I" else "dev"]
            anchor=check(baseline,dev,test,runs,f,p)
            entry={k:x[k] for k in ("frame","op","api_merged","url","level","basis","operator","panel")}
            entry.update(pr=p,phase=PRIMARY[f],mapped=int(bool(x["panel"])))
            subjects.append(dict(**entry,**anchor))
            if not x["panel"]:
                continue
            case=gates[p,x["panel"]]
            by=group(expected[p],lambda v:int(v["index"]))
            inputs=[t for t in work if int(t["index"]) in by]
            assert len(inputs)==len(by) and dev[0] in inputs
            assert all(int(t[x["panel"]]) for t in inputs)
            outcome=check(case,inputs,test,runs,f,p)
            both=summary[p].get("reported_pass")
            paired=dict(**entry,anchor_admitted=anchor["admitted"],anchor_repeated=anchor["repeated"],
                        inputs=len(inputs),**summary[p],**outcome)
            if both is not None:
                paired.update(both=int(both and outcome["admitted"]),both_repeat=int(both and outcome["repeated"]))
            panels.append(paired)
            for t in inputs:
                i=int(t["index"])
                for device,part in group(by[i],lambda v:v["device"]).items():
                    comp=dict(frame=f,pr=p,index=i,device=device,exact=summary[p]["exact"],entries=len(part),
                              valid=t["valid"],eligible=outcome["eligible"])
                    if summary[p]["exact"]:
                        comp["published"]=gm(float(v["speedup"]) for v in part)
                    if int(t["valid"]):
                        comp.update(local0=1/float(t["ratio0"]),local=1/float(t["ratio"]),
                                    local_harm=int(t["harmed"]),local_gain=int(t["gain"]))
                    matched.append(comp)
    return dict(subjects=subjects,panels=panels,matched=matched,
                devices=[t for t in reports if t["frame"] in include])


def count(name,subset,rows):
    yes=[v for v in rows if v["admitted"]]
    repeated=[v for v in yes if v["repeated"]]
    return dict(gate=name,subset=subset,prs=len(rows),eligible=sum(v["eligible"] for v in rows),
                admitted=len(yes),confirmed=sum(v["confirmed"] for v in yes),
                inputs=sum(v["held_harmed"] for v in yes),plus2=sum(v["confirm_plus2"] for v in yes),
                repeated=len(repeated),confirm_repeat=sum(v["confirmed"] for v in repeated),
                confirmed_prs=" ".join(str(v["pr"]) for v in yes if v["confirmed"]))


def counts(subjects,panels,**_):
    for name,rows in (("anchor",subjects),("panel",panels)):
        yield count(name,"inventory",rows)
        for f,g in group(rows,lambda v:v["frame"]).items():
            yield count(name,f,g)
        if name=="anchor":
            yield count(name,"numeric",[v for v in rows if v["basis"] in ("pair","gain")])
            yield count(name,"paired",[v for v in rows if v["basis"]=="pair"])
            yield count(name,"operator_pair",[v for v in rows if v["operator"]=="pair"])
            yield count(name,"mapped",[v for v in rows if v["mapped"]])
            continue
        exact=[v for v in rows if v["exact"]]
        for label,g in (("exact",exact),("reported_pass",[v for v in exact if v["reported_pass"]]),
                        ("reported_all",[v for v in exact if v["reported_pass"] and v["reported_all"]]),
                        ("reported_non_alt",[v for v in exact if v["reported_pass"] and not v["alternatives"]])):
            yield count(name,label,g)


def main(dest=ROOT):
    tables=reconstruct(dest)
    assert len(tables["subjects"])==52 and len(tables["panels"])==16
    assert len({(v["pr"],v["index"]) for v in tables["matched"]})==137
    full={v["url"]:v for v in read(dest/"frontier_inventory.csv") if v["frame"] in FILES}
    assert len(full)==52
    for v in tables["subjects"]:
        q=full[v["url"]]
        for k in ("eligible","admitted","repeated"):
            assert v[k]==int(q[k])
        if v["admitted"]:
            assert v["confirmed"]==int(q["harm"]) and v["held_harmed"]==int(q["losses"])
    tables["counts"]=list(counts(**tables))
    for k,v in tables.items():
        write_csv(dest/f"review_{k}.csv",v)
    for r in tables["counts"]:
        if r["subset"] in ("mapped","inventory","reported_pass"):
            print(r)


if __name__=="__main__":
    main()
