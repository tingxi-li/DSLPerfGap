"""Offline analysis of the ONNX Runtime project replication."""
from collections import Counter
import json
from statistics import median

import numpy as np

from .build import RESULTS
from .ggml_report import elapsed,gate
from .graph_report import by,ROOT
from .ort_frame import OPS,revisions
from .ort_preflight import validate,check_manifest
from .ort_design import PHASES,sequence,arms,seed,state,verify
from .policies import strategy_rows,summarize
from .stats import data,write_csv,pair,bound


def load(run,manifest,cells,checks,nodes,root):
    sig=by(cells,("pr","index"))
    lines=data(root/"ort"/f"ort-{run}.jsonl.gz")
    assert lines[0]["seed"]==seed(run)
    assert lines[1]["kind"]=="change" and not lines[1]["smoke"] and lines[1]["builds"]==manifest
    assert lines[-2]["kind"]=="complete" and lines[-2]["count"]==len(cells)
    groups=by(lines[2:-2],("pr","index"))
    assert groups.keys()==sig.keys()
    invalid=[]
    for j,((key,group),x) in enumerate(zip(groups.items(),sequence(run),strict=True)):
        pr,i=key
        assert (x["pr"],x["index"])==key and state(x)==sig[key][0]
        assert group[0]["kind"]=="case" and group[0]["params"]==state(x)
        assert group[0]["input_seed"]==1_000_000_000*(1+run)+1000*pr+x["source_id"]
        assert all(s["run"]==run and s["pos"]==j for s in group)
        row=dict(pr=pr,index=i,op=x["op"],run=run)
        stages=[]
        valid=True
        for c in group:
            if c["kind"]!="check":
                continue
            stages.append(c["stage"])
            correct=(c["intact"] and c["metadata"] and c["guards"] and not any(c["wrong"].values()))
            assert c["valid"]==correct and set(c["wrong"])==set(arms(x))
            valid=valid and correct
            for arm,k in c["wrong"].items():
                checks.append(dict(**row,arm=arm,stage=c["stage"],wrong=k,intact=int(c["intact"]),
                                   metadata=int(c["metadata"]),guards=int(c["guards"]),valid=int(correct)))
        if not valid:
            invalid.append([pr,i])
        info=[s for s in group if s["kind"]=="setup"]
        timed={s["phase"]:s for s in group if s["kind"]=="time"}
        if info:
            meta,=info
            assert group[-1]["kind"]=="finish" and group[-1]["valid"]==valid
            assert set(timed)==set(PHASES) and stages==["initial","captured",*timed]
            assert len(group)==9
            validate(x,meta["nodes"])
            for arm,items in sorted(meta["nodes"].items()):
                for k,item in enumerate(items):
                    nodes.append(dict(**row,arm=arm,j=k,**item))
        else:
            assert not valid and not timed and group[-1]["kind"]=="invalid"
            assert stages in (["initial"],["initial","captured"])
        for phase in PHASES:
            pairs=[("old","new","primary")]
            if x["control"]:
                pairs.extend([("old",x["control"],"control"),("new",x["control"],"vs_new")])
            for old,new,relation in pairs:
                record=dict(**row,phase=phase,relation=relation,left=old,right=new,valid=int(valid),
                            stages=len(stages),setup_s=info[0]["elapsed"] if info else None,
                            prefix=info[0]["input_prefix"] if info else "",seconds=group[-1].get("elapsed"))
                if timed:
                    times=elapsed(timed[phase],arms(x))
                    aa=pair(times["old"],times["aa"])
                    a,b=times[old],times[new]
                    record.update(**pair(a,b),aa=aa["ratio"],aalo=aa["lo"],aahi=aa["hi"],aa_us=aa["delta"],
                                  strict_lo=bound(np.divide(b,a),2*2*len(cells)),
                                  stable=int(1/1.05<=aa["ratio"]<=1.05 or abs(aa["delta"])<2),
                                  wall_s=timed[phase]["wall_s"])
                yield record
    assert invalid==lines[-2]["failures"]


def condense(cases,trials):
    lookup={(r["pr"],r["index"]):r for r in cases}
    seen={}
    for (pr,i,phase,key),group in sorted(by(trials,("pr","index","phase","relation")).items()):
        a,b,c=sorted(group,key=lambda t:t["run"])
        assert [a["run"],b["run"],c["run"]]==[0,1,2]
        x=lookup[pr,i]
        row=dict(**x,phase=phase,relation=key,left=a["left"],right=a["right"],
                 timed=sum("ratio" in z for z in group),valid=int(all(z["valid"] for z in group)),
                 seconds0=a["seconds"])
        for z in group:
            row["ratio"+str(z["run"])]=z.get("ratio")
            if z["prefix"]:
                ident=(pr,x["source_id"],z["run"])
                assert z["prefix"]==seen.setdefault(ident,z["prefix"])
            assert (z["left"],z["right"])==(a["left"],a["right"])
        if row["valid"]:
            assert row["timed"]==3
            lo,hi=min(b["lo"],c["lo"]),max(b["hi"],c["hi"])
            delta_lo=min(b["delta_lo"],c["delta_lo"])
            strict=min(b["strict_lo"],c["strict_lo"])
            stable=min(b["stable"],c["stable"])
            row.update(harmed=int(lo>1.20),gain=int(hi<1/1.10),alarm=int(a["ratio"]>1.20),
                       adjusted=int(strict>1.2),harm2=int(lo>1.20 and delta_lo>2),stable=stable,
                       robust=int(lo>1.20 and strict>1.20 and delta_lo>2 and stable),
                       lower=lo,upper=hi,delta_lower=delta_lo,strict_lo=strict,
                       aa_harm=int(min(b["aalo"],c["aalo"])>1.2),
                       aa=max(abs(z["aa"]-1) for z in (b,c)),
                       **{k:median(z[k] for z in group) for k in ("ratio","old_us","new_us","delta")})
        yield row


def screen(cells,what,authors):
    selected=[x for x in cells if x[what]]
    held=[x for x in cells if x["core"] and not x["dev"]]
    pr=cells[0]["pr"]
    assert len(held)==16 and all(x["pr"]==pr for x in cells)
    assert len(selected)>0 and not any(x[what] for x in held)
    complete=all(x["valid"] for x in selected+held)
    out=dict(phase=cells[0]["phase"],study="ort",project="onnxruntime",id=pr,pr=pr,op=OPS[pr],
             author=authors[pr],gate=what,examples=len(selected),anchor="public" if cells[0]["public"] else "proxy",
             n_held=len(held),complete=int(complete),primary=0,repeated=0,harm=None)
    if all(x["valid"] for x in selected):
        for r in range(3):
            status=gate([x["ratio"+str(r)] for x in selected])
            out.update({k+str(r):v for k,v in status.items()})
        out["primary"]=int(complete and out["passed0"])
        out["repeated"]=int(out["primary"] and out["passed1"] and out["passed2"])
    if complete:
        worst=max(held,key=lambda v:v["ratio"])
        out.update(harm=int(any(x["harmed"] for x in held)),worst=worst["ratio"],worst_index=worst["index"],
                   gains=sum(x["gain"] for x in held),all_harmed=int(all(x["harmed"] for x in held)),
                   harmful_inputs=sum(x["harmed"] for x in held),
                   robust_inputs=sum(x["robust"] for x in held),
                   robust=int(any(x["robust"] for x in held)),
                   consistent=int(out["repeated"] and any(x["robust"] for x in held)),
                   aa_harms=sum(x["aa_harm"] for x in held),alarms=sum(x["alarm"] for x in held),
                   adjusted=int(any(x["adjusted"] for x in held)),floor=int(any(x["harm2"] for x in held)))
    return out,held


def aggregate(items,name):
    admitted=[x for x in items if x["primary"]]
    harmed=[x for x in admitted if x["harm"]]
    return dict(phase=items[0]["phase"],gate=items[0]["gate"],subset=name,n=len(items),
                valid=sum(x["complete"] for x in items),admitted=len(admitted),harmed=len(harmed),
                tested=len(admitted)*16,harm_cases=sum(x["harmful_inputs"] for x in admitted),
                gain_cases=sum(x["gains"] for x in admitted),aa_harms=sum(x["aa_harms"] for x in admitted),
                repeated=sum(x["repeated"] for x in admitted),consistent=sum(x["consistent"] for x in admitted),
                adjusted=sum(x["adjusted"] for x in admitted),floor=sum(x["floor"] for x in admitted),
                robust=sum(x["robust"] for x in admitted),operators=len({x["op"] for x in admitted}),
                harmed_ops=len({x["op"] for x in harmed}),authors=len({x["author"] for x in admitted}),
                harmed_authors=len({x["author"] for x in harmed}))


def bounds(gates):
    for (phase,panel),items in sorted(by(gates,("phase","gate")).items()):
        yield aggregate(items,"all")
        if panel=="dev":
            for kind in ("public","proxy"):
                yield aggregate([x for x in items if x["anchor"]==kind],kind)
            first={op:next(k for k in OPS if OPS[k]==op) for op in OPS.values()}
            yield aggregate([x for x in items if x["pr"]==first[x["op"]]],"first")
            for author in sorted({x["author"] for x in items}):
                yield aggregate([x for x in items if x["author"]!=author],"except-"+str(author))
            for op,group in sorted(by(items,("op",)).items()):
                yield aggregate(group,"op-"+op[0])


def report(root=RESULTS,dest=ROOT):
    verify()
    manifest=check_manifest(root)
    authors={k:int(v["author"]) for k,v in revisions().items()}
    cases=sorted(map(state,sequence(0)),key=lambda p:(p["pr"],p["index"]))
    checks,nodes=[],[]
    trials=[z for run in range(3) for z in load(run,manifest,cases,checks,nodes,root)]
    results=list(condense(cases,trials))
    main=[x for x in results if x["relation"]=="primary"]
    gates,strategies,policy=[],[],[]
    for (phase,pr),items in sorted(by(main,("phase","pr")).items()):
        assert items[0]["index"]==0 and items[0]["dev"]
        for what in ("dev","public") if items[0]["public"] else ("dev",):
            g,held=screen(items,what,authors)
            gates.append(g)
            if what=="dev" and g["primary"]:
                strategies.extend(dict(**r,phase=phase) for r in strategy_rows(g,held))
    for phase in PHASES:
        group=[g for g in gates if g["gate"]=="dev" and g["phase"]==phase]
        replay=[x for x in strategies if x["phase"]==phase]
        assert len(group)==len(OPS)
        policy+=list(summarize(group,replay,phase))
    summary=list(bounds(gates))
    for key,values in dict(checks=checks,layouts=nodes,runs=trials,cells=results,gates=gates,
                           summary=summary,strategy=strategies,policies=policy).items():
        write_csv(dest/f"ort_{key}.csv",values)
    return summary


if __name__=="__main__":
    for row in report():
        if row["subset"]=="all":
            print(row)
