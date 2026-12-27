"""Report native geometry, logit exclusions and paired timing evidence independently."""
from collections import Counter
from statistics import median
from .build import RESULTS,HERE
from .design import read
from .graph_report import ROOT,by
from .light_decisions import enough,pair
from .rms_model_plan import ARMS,MODELS,PHASES,names,endpoint,expected,gate,plan
from .rms_model_suite import checked
from .stats import write_csv,lower_rank

FAMILY=16*3*8*2*2*2*2
assert lower_rank(31,FAMILY)==4
LABELS=("gain","loss","inside","open","unstable","invalid")


def logit(t,r,a,v):
    out=dict(**t,run=r,arm=a)
    for side in ("old","stock"):
        q=v[side]
        out.update({side+"_"+k:x for k,x in q.items()})
        out[side+"_pass"]=int(gate(q))
    return out


def block(t,r,phase,time):
    values={a:enough(time["samples"]["norm_"+a]) for a in names(phase)}
    for key,(a,base,dup) in endpoint(t,phase).items():
        negative=pair(values[base],values[dup],1)
        h=negative["ratio"]
        stable=(100*abs(negative["num"]-negative["den"])<negative["den"] if phase=="model"
                else 20/21<=h<=1.05 or abs(negative["delta"])<2)
        rec=dict(model=t["model"],index=t["index"],run=r,phase=phase,contrast=key,arm=a,ref=base,duplicate=dup,
                 stable=int(stable),control_ratio=h,control_delta=negative["delta"])
        for name,src in (("main",base),("copy",dup)):
            score=pair(values[src],values[a],1)
            rec.update({name+"_"+k:v for k,v in score.items()})
        yield rec


def decision(lo,hi,phase,valid,stable):
    if not valid:
        return "invalid"
    if not stable:
        return "unstable"
    assert 0<lo<=hi
    a,b,c=(.99,1.01,1.01) if phase=="model" else (10/11,1.10,1.20)
    if lo>c: return "loss"
    if hi<a: return "gain"
    return "inside" if lo>a and hi<b else "open"


def effects(t,phase,key,logs,runs):
    a,base,dup=endpoint(t,phase)[key]
    assert len(logs)==len(ARMS)*4
    seq=sorted(runs,key=lambda q:q["run"])
    assert [v["run"] for v in seq]==[0,1,2]
    assert all((q["phase"],q["contrast"],q["arm"],q["ref"],q["duplicate"])==(phase,key,a,base,dup) for q in seq)
    related=[v for v in logs if v["arm"] in (a,base,dup)]
    assert len(related)==12
    ok=all(v["old_pass"] for v in related)
    valid=phase!="model" or ok
    confirm=seq[1:]
    stable=all(v["stable"] for v in confirm)
    routes=expected(t,a,phase)
    out=dict(**t,phase=phase,contrast=key,arm=a,ref=base,logit_ok=int(ok),valid=int(valid),stable=int(stable),
             worst=max(v["old_rel"] for v in related),top1=int(all(v["old_top1"] for v in related)),
             strict=int(all(v["old_strict"] for v in related)),exact=int(all(v["old_equal"] for v in related)),
             stock=int(all(v["stock_pass"] for v in related)),max_stock=max(v["stock_rel"] for v in related))
    for name in ("old","v8","v4","split"):
        out["calls_"+name]=routes[name]
    for r,x in enumerate(seq):
        out[f"logit{r}"]=int(all(v["old_pass"] for v in related if v["run"]==r))
        out[f"control{r}"]=x["control_ratio"]
    out["pre_logit"]=int(all(v["old_pass"] for v in related if v["run"]==3))
    for name in ("before","after","ratio","delta"):
        out[name]=median(v["main_"+name] for v in confirm) if valid else ""
    out["pct"]=100*(out["ratio"]-1) if valid else ""
    for tag,k,j in (("","lo","hi"),("joint_","low","high")):
        lo=min(v[z+"_"+k] for v in confirm for z in ("main","copy"))
        hi=max(v[z+"_"+j] for v in confirm for z in ("main","copy"))
        out[tag+"label"]=decision(lo,hi,phase,valid,stable)
        out[k]=lo if valid else ""
        out[j]=hi if valid else ""
    return out


def summarize(cells):
    for (phase,key),group in by(cells,("phase","contrast")).items():
        assert len(group)==16
        for name in ("all",*MODELS):
            part=[x for x in group if name=="all" or x["model"]==name]
            out=dict(phase=phase,contrast=key,model=name,settings=len(part),
                     **{k:sum(v[k] for v in part) for k in ("valid","exact","strict","top1","stock","logit_ok")})
            for k in ("old","v8","v4","split"):
                out["calls_"+k]=sum(v["calls_"+k] for v in part)
            for tag in ("","joint_"):
                counts=Counter(q[tag+"label"] for q in part)
                assert set(counts)<=set(LABELS)
                out.update({tag+k:counts[k] for k in LABELS})
            assert out["valid"]==len(part)-out["invalid"]
            yield out


def main(root=RESULTS,dest=ROOT):
    logs=[]
    blocks=[]
    tags={}
    sites=read(dest/"balanced_changes.csv")
    assert {x["pr"] for x in sites if x["rule"]=="loss" and int(x["edited_loss"]) and
            not int(x["held_loss"])}=={"77098"}
    for key in MODELS:
        for r in (3,0,1,2):
            folder=HERE/"attempts/rms_model_preflight" if r==3 else root/"rms_model"
            for t,case,refs,graphs,clocks in checked(folder,key,r,root):
                assert len(case["inputs"]["0"]["ids"])==64
                tags.setdefault((key,t["index"]),set()).add(case["inputs"]["0"]["ids"])
                logs.extend(logit(t,r,a,refs[a]) for a in ARMS)
                for phase,time in clocks.items():
                    blocks.extend(block(t,r,phase,time))
    assert len(tags)==16 and all(len(g)==4 for g in tags.values())
    grouped=by(logs,("model","index"))
    runs=by(blocks,("model","index","phase","contrast"))
    cells=[]
    for key in MODELS:
        for t in sorted(plan(key,0),key=lambda q:q["index"]):
            idx=(key,t["index"])
            for phase in PHASES:
                for k in endpoint(t,phase):
                    cells.append(effects(t,phase,k,grouped[idx],runs[*idx,phase,k]))
    totals=list(summarize(cells))
    assert (len(logs),len(blocks),len(cells),len(totals))==(640,912,304,57)
    for name,data in (("logits",logs),("runs",blocks),("cells",cells),("totals",totals)):
        write_csv(dest/f"rms_model_{name}.csv",data)
        print(name,len(data))


if __name__=="__main__":
    main()
