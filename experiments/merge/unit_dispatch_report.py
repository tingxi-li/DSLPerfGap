"""Reproduce observed reversals, then test the fixed host-only branch predictions."""
from collections import Counter
from statistics import median
from .build import RESULTS,HERE
from .design import read
from .graph_report import ROOT,by
from .neighbors_report import pair,ticks
from .stats import lower_rank,write_csv
from .unit_dispatch_build import TOP,RMS,TARGETS
from .unit_dispatch_design import ARMS,PREP,CHANGED,pairs,path,settings,verify
from .unit_dispatch_suite import checked

FAMILY=128*2*9*2*2*2*2
assert lower_rank(31,FAMILY)==3
MODES=("","joint_")


def verdict(valid,stable,lo,hi):
    if not valid: return "invalid"
    if not stable: return "unstable"
    assert 0<lo<=hi
    if lo>1.20: return "loss"
    if hi<10/11: return "gain"
    if lo>10/11 and hi<1.10: return "inside"
    return "open"


def block(t,r,item):
    samples={a:ticks(item["samples"]["edit_"+a]) for a in ARMS[t["pr"]]}
    dup=pair(samples["old"],samples["aa"])
    for key,(arm,ref) in pairs(t).items():
        cell=dict(pr=t["pr"],index=t["index"],run=r,phase=item["phase"],comparison=key,arm=arm,
                  reference=ref,control_ratio=dup["ratio"],control_delta=dup["delta"],
                  stable=int(20/21<=dup["ratio"]<=1.05 or abs(dup["delta"])<2))
        for a in ([ref,"aa"] if ref=="old" else [ref]):
            rel=pair(samples[a],samples[arm])
            cell.update({a+"_"+k:v for k,v in rel.items()})
        yield cell


def effect(t,phase,kind,runs,valid):
    x,ref=pairs(t)[kind]
    ordered=sorted(runs,key=lambda v:v["run"])
    q=dict(**t,phase=phase,comparison=kind,arm=x,reference=ref,route=path(t,x),valid=int(valid),
           stable=0,label="invalid",joint_label="invalid",plus2=0,joint_plus2=0)
    if not valid:
        return q
    assert [r["run"] for r in ordered]==[0,1,2]
    for i,v in enumerate(ordered):
        assert (v["pr"],v["index"],v["phase"],v["comparison"])==(t["pr"],t["index"],phase,kind)
        q[f"ratio{i}"]=v[ref+"_ratio"]
        q[f"control{i}"]=v["control_ratio"]
    held=ordered[1:]
    q["stable"]=int(all(r["stable"] for r in held))
    for k in ("before","after","ratio","delta"):
        q[k]=median(r[ref+"_"+k] for r in held)
    controls=(ref,"aa") if ref=="old" else (ref,)
    for key,reducer in (("lo",min),("hi",max),("low",min),("high",max),("dlo",min),("dlow",min)):
        q[key]=reducer(row[a+"_"+key] for a in controls for row in held)
    for tag,a,b in (("","lo","hi"),("joint_","low","high")):
        q[tag+"label"]=verdict(True,q["stable"],q[a],q[b])
        q[tag+"plus2"]=int(q[tag+"label"]=="loss" and q["d"+a]>2)
    assert q["joint_label"] in ("open",q["label"])
    return q


def compare(table):
    units=by(table,("pr","group","phase"))
    for (p,group,phase),series in units.items():
        scores={(t["step"],t["comparison"]):t for t in series}
        assert len(scores)==len(series)==4*len(pairs(series[0]))
        original=scores[0,"native"]
        for step in ((-1,) if p==TOP else (-1,1)):
            edit=scores[step,"native"]
            topic=original["topic"]
            primary=step==CHANGED[p]
            if topic=="predict" and not primary:
                topic="other_side"
            row=dict(pr=p,phase=phase,group=group,topic=topic,m=original["m"],n=original["n"],
                     step=step,start=original["index"],end=edit["index"],primary=int(primary))
            selected={"origin":original,"edited":edit,"default":scores[0,"copy"],
                      "edit_default":scores[step,"copy"]}
            if p==TOP:
                selected.update(forced=scores[0,"cap1"],restore=scores[step,"cap2"],
                                wider=scores[step,"cap5"])
            else:
                selected.update(forced=scores[0,"fallback"],moved=scores[0,"unaligned"],
                                restore=scores[0,"narrow"],matched=scores[0,"alias1"])
            row["valid"]=int(all(v["valid"] for v in selected.values()))
            row["stable"]=int(all(v["stable"] for v in selected.values()))
            for name,t in selected.items():
                row[name]=t.get("ratio","")
                row[name+"_label"]=t["label"]
            for prefix in MODES:
                def is_label(k,label):
                    return selected[k][prefix+"label"]==label
                flipped=is_label("origin","gain") and is_label("edited","loss")
                row[prefix+"reversal"]=int(flipped)
                row[prefix+"reversal2"]=int(flipped and edit[prefix+"plus2"])
                row[prefix+"copied"]=int(is_label("default","inside") and is_label("edit_default","inside"))
                row[prefix+"induced"]=int(is_label("origin","gain") and is_label("forced","loss"))
                row[prefix+"regained"]=int(is_label("edited","loss") and is_label("restore","gain")) if p==TOP else ""
                row[prefix+"shifted"]=int(is_label("origin","gain") and is_label("moved","loss")) if p==RMS else ""
                row[prefix+"alias"]=int(is_label("matched","inside")) if p==RMS else ""
                row[prefix+"narrow_gain"]=int(is_label("restore","gain")) if p==RMS else ""
                controls=("induced","regained") if p==TOP else ("induced","shifted","alias")
                row[prefix+"complete"]=int(flipped and row[prefix+"copied"] and all(row[prefix+k] for k in controls))
            yield row


def counts(paired):
    for (p,phase,topic),cases in by(paired,("pr","phase","topic")).items():
        stats=dict(pr=p,phase=phase,topic=topic,total=len(cases),
                   valid=sum(v["valid"] for v in cases),stable=sum(v["stable"] for v in cases))
        for tag in MODES:
            for k in ("reversal","reversal2","copied","induced","regained","shifted","alias","narrow_gain","complete"):
                name=tag+k
                values=[r[name] for r in cases if r[name]!=""]
                assert not values or len(values)==len(cases)
                stats[name]=sum(values) if values else ""
        yield stats


def main(root=RESULTS,dest=ROOT):
    tests=verify()
    rows=[]
    checks=[]
    stamps={}
    for p in TARGETS:
        for r in (3,0,1,2):
            folder=HERE/"attempts/unit_dispatch_preflight" if r==3 else root/"unit_dispatch"
            for t,c,setup,ok,clocks in checked(folder,p,r,root):
                assert set(setup["paths"].values())
                ident=c["signature"]
                if p==TOP:
                    assert stamps.setdefault((p,r,t["group"]),ident)==ident
                checks.append(dict(pr=p,index=t["index"],run=r,valid=int(ok),fingerprint=ident,
                                   route=path(t,"new"),elapsed=setup["elapsed"]))
                for x in clocks:
                    rows.extend(block(t,r,x))
    assert len(checks)==512
    assert len(stamps)==48 and all(len({stamps[TOP,r,j] for r in range(4)})==4 for j in range(12))
    records=by(checks,("pr","index"))
    jobs=by(rows,("pr","index","phase","comparison"))
    table=[]
    for t in tests:
        key=t["pr"],t["index"]
        assert sorted(x["run"] for x in records[key])==[0,1,2,3]
        valid=all(v["valid"] for v in records[key])
        for phase in PREP:
            for kind in pairs(t):
                table.append(effect(t,phase,kind,jobs[*key,phase,kind],valid))
    assert len(table)==2112
    links=list(compare(table))
    summary=list(counts(links))
    assert len(links)==104 and len(summary)==14
    # The original direct reversals define the seen cases, never the predicted ones.
    historical=[x for x in read(dest/"neighbors_links.csv")
                if x["primary"]==x["unit"]==x["reversal"]=="1"]
    assert Counter(int(x["pr"]) for x in historical)=={TOP:2,RMS:6}
    case={(int(v["pr"]),int(v["step"]),int(v["m"]),int(v["n"])) for v in links if v["topic"]=="seen"}
    from json import loads
    grid={(int(x["pr"]),x["index"]):loads(x["params"]) for x in read(HERE/"neighbors_grid.csv")}
    actual=set()
    for x in historical:
        p=int(x["pr"])
        args=grid[p,x["origin"]]
        actual.add((p,int(x["after"])-int(x["before"]),args["m"],args["n"]))
    assert len(case)==8 and actual==case
    for key,body in (("checks",checks),("runs",rows),("effects",table),("pairs",links),("summary",summary)):
        write_csv(dest/f"unit_dispatch_{key}.csv",body)
        print(key,len(body))


if __name__=="__main__":
    main()
